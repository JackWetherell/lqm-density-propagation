"""Tests of the current probe of E002b (brief.md, section 6), on synthetic data and a small network.

Each check runs twice: on what the module produces, and on a deliberately broken input that it
has to catch. No test here reads a stored trajectory. One reads the documents of the stored run,
not its archives, and is skipped where the run is absent.
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
import torch

import data
import probe
from model import Config, Model

SCALES = {"y_rms": 0.02, "u_rms": 0.05, "v0_rms": 0.9}
SMALL = Config(width=16, heads=2, mlp_width=32, blocks=2, condition_width=4)
FAMILIES = {"train": {"single": ["TRA1"], "asymmetric": ["TRA2"]}, "validation": {"symmetric": ["VAL1"]}}
LINK_OFFSET = data.LINK_CROP.start      # the first link of the crop on the stored grid


# ---- helpers

def make_rows(n_train_families: int = 6, n_validation_families: int = 6, windows: int = 30,
              patches: int = 16, seed: int = 0) -> probe.Rows:
    """Rows of synthetic families, two per class in each split, with random labels."""
    generator = np.random.default_rng(seed)
    n_families = n_train_families + n_validation_families
    per_family = windows * patches
    family = np.repeat(np.arange(n_families), per_family)
    patch = np.tile(np.arange(patches), n_families * windows)
    n_rows = family.size
    boundary = generator.normal(size=n_rows)
    boundary[patch == patches - 1] = np.nan
    return probe.Rows(train=family < n_train_families, family=family, cls=(family % 3).astype(np.int64),
                      patch=patch, well=np.abs(patch - 7.5) < 3, internal=generator.normal(size=(n_rows, 7)),
                      boundary=boundary)


def planted(rows: probe.Rows, n_features: int = 12, noise: float = 1e-3, seed: int = 1):
    """Features and seven labels that are a fixed linear function of them, plus a little noise."""
    generator = np.random.default_rng(seed)
    n_rows = rows.train.size
    x = generator.normal(size=(n_rows, n_features)) * generator.uniform(0.1, 30.0, n_features) + 5.0
    x[:, 3] = 0.2                                              # a feature that never varies
    x = x.astype(np.float32)
    mixing = generator.normal(size=(n_features, 7))
    y = x.astype(np.float64) @ mixing + generator.normal(size=7) + noise * generator.normal(size=(n_rows, 7))
    return x, y


def direct_r2(y: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    """R^2 over the links together and RMSE, written out on the rows."""
    residual = ((predicted - y) ** 2).sum()
    total = ((y - y.mean(axis=0)) ** 2).sum()
    return 1.0 - residual / total, float(np.sqrt(residual / y.size))


def small_model(seed: int = 0, dtype=torch.float32) -> Model:
    torch.manual_seed(seed)
    x = (torch.arange(SMALL.n_points) - (SMALL.n_points - 1) / 2) * SMALL.dx_bohr
    return Model(SMALL, SCALES, x).to(dtype)


def save_checkpoint(path, model: Model, epoch: int = 0):
    torch.save({"model": model.state_dict(), "optimiser": {}, "describe": model.describe(),
                "state": {"epoch": epoch, "update": 7 * epoch, "record": {"run_id": "toy"}}}, path)
    return path


@pytest.fixture(scope="module")
def examples(source) -> probe.Examples:
    return probe.load_examples(source, FAMILIES)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return save_checkpoint(tmp_path_factory.mktemp("probe") / "initial.pt", small_model())


# ---- the readout

def test_a_planted_linear_relation_is_recovered_and_shuffled_labels_are_not():
    rows = make_rows()
    x, y = planted(rows)
    scores, readout = probe.probe(x, y, rows)
    everything = scores["validation"]["all"]["all_patches"]
    # The penalty shrinks the weights by about one part in a thousand, and no more.
    assert everything["r2"] > 0.9999 and everything["rmse"] < 2e-3 * y.std()
    assert all(value > 0.9999 for value in everything["r2_by_link"])
    assert scores["train"]["r2"] > 0.9999 and scores["train"]["rows"] == int(rows.train.sum())
    assert scores["features"] == 12 and scores["features_constant_on_training_rows"] == 1
    assert not readout.kept[3] and np.count_nonzero(readout.weights[3]) == 0
    for cls in probe.CLASSES:
        for region in probe.REGIONS:
            assert scores["validation"][cls][region]["r2"] > 0.9999
    # Shuffled labels. The weights fitted to them are noise of relative size sqrt(F / N) per
    # link, which costs F / N = 0.004 of R^2. Here the features explain the true labels fully,
    # so that noise also has a random overlap with the true weights of order 1 / sqrt(F): a
    # term of either sign and of size 2 / sqrt(N) = 0.037 for N = 2,880. Three times that bounds it.
    control = scores["shuffled_labels"]["all"]["all_patches"]
    bound = 3 * 2 / np.sqrt(rows.train.sum())
    assert 0.1 < bound < 0.12 and abs(control["r2"]) < bound and abs(control["r2_p95"]) < bound
    # Broken input: labels that do not depend on the features must not score as recovered.
    noise, _ = probe.probe(x, rows.internal, rows)
    assert abs(noise["validation"]["all"]["all_patches"]["r2"]) < 0.02


def test_the_ridge_minimises_mean_squared_error_plus_the_penalty_on_squared_weights():
    generator = np.random.default_rng(3)
    x = generator.normal(size=(40, 5)) * [1.0, 4.0, 0.3, 2.0, 9.0] + 2.0
    y = generator.normal(size=(40, 2))
    readout = probe.fit_ridge(x, y)
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    assert np.allclose(readout.mean, x.mean(axis=0)) and np.allclose(readout.scale, x.std(axis=0))

    def gradient(weights: np.ndarray, intercept: np.ndarray, penalty_per_row: float) -> np.ndarray:
        residual = y - intercept - z @ weights
        return -2.0 * z.T @ residual / len(x) + 2.0 * penalty_per_row * weights

    # Stationary for (1 / N) sum squared error + 0.001 sum W^2, with a free intercept ...
    assert np.abs(gradient(readout.weights, readout.intercept, probe.PENALTY)).max() < 1e-12
    assert np.abs((y - probe.predict(readout, x)).mean(axis=0)).max() < 1e-12
    # ... and not for the other reading, sum squared error + 0.001 sum W^2.
    assert np.abs(gradient(readout.weights, readout.intercept, probe.PENALTY / len(x))).max() > 1e-5
    # The intercept is free: a constant added to the labels moves it and nothing else.
    moved = probe.fit_ridge(x, y + 100.0)
    assert np.allclose(moved.weights, readout.weights, atol=1e-12)
    assert np.allclose(moved.intercept, readout.intercept + 100.0)
    # A penalty that is far too large shrinks the weights: the penalty is in the solve.
    assert np.abs(probe.fit_ridge(x, y, penalty=1e3).weights).max() < 1e-2 * np.abs(readout.weights).max()


def test_each_link_is_its_own_problem():
    generator = np.random.default_rng(4)
    x, y = generator.normal(size=(60, 4)), generator.normal(size=(60, 3))
    together = probe.fit_ridge(x, y)
    for link in range(3):
        alone = probe.fit_ridge(x, y[:, link:link + 1])
        assert np.allclose(alone.weights[:, 0], together.weights[:, link], atol=1e-14)


def test_standardisation_and_coefficients_use_training_rows_only():
    rows = make_rows()
    x, y = planted(rows)
    _, reference = probe.probe(x, y, rows)

    def same(readout: probe.Readout) -> bool:
        return all(np.array_equal(a, b) for a, b in zip(readout, reference))

    outlier = x.copy()
    outlier[np.flatnonzero(~rows.train)[5]] = 1e6             # a validation row
    scores, readout = probe.probe(outlier, y, rows)
    assert same(readout), "a validation row changed the readout"
    assert scores["validation"]["all"]["all_patches"]["rmse"] > 1.0   # and the outlier is scored
    label = y.copy()
    label[np.flatnonzero(~rows.train)[5]] = 1e6
    assert same(probe.probe(x, label, rows)[1]), "a validation label changed the readout"
    # Broken input: the same outlier in a training row must change the readout.
    outlier = x.copy()
    outlier[np.flatnonzero(rows.train)[5]] = 1e6
    assert not same(probe.probe(outlier, y, rows)[1])


def test_a_constant_target_scores_none():
    rows = make_rows()
    x, y = planted(rows)
    held_out = ~rows.train
    constant = y.copy()
    constant[held_out] = 0.37                                 # every validation label one value
    scores, _ = probe.probe(x, constant, rows)
    for cls in ("all",) + probe.CLASSES:
        entry = scores["validation"][cls]["all_patches"]
        assert entry["r2"] is None and entry["r2_p05"] is None and entry["r2_p95"] is None
        assert entry["r2_by_link"] == [None] * 7 and entry["r2_resamples_defined"] == 0
        assert entry["rmse"] > 0 and entry["rmse_p05"] <= entry["rmse"] <= entry["rmse_p95"]
    # One constant link of seven: that link is undefined and the seven together are not.
    one = y.copy()
    one[held_out, 2] = -1.5
    entry = probe.probe(x, one, rows)[0]["validation"]["all"]["all_patches"]
    assert entry["r2_by_link"][2] is None and entry["r2"] is not None
    assert all(value is not None for link, value in enumerate(entry["r2_by_link"]) if link != 2)
    # One class constant: only that class is undefined.
    single = y.copy()
    single[held_out & (rows.cls == 0)] = 2.0
    scores = probe.probe(x, single, rows)[0]["validation"]
    assert scores["single"]["all_patches"]["r2"] is None and scores["symmetric"]["all_patches"]["r2"] is not None
    # Broken input: labels that vary by one unit in the last place are not constant.
    varying = constant.copy()
    varying[np.flatnonzero(held_out)[0], :] = np.nextafter(0.37, 1.0)
    assert probe.probe(x, varying, rows)[0]["validation"]["all"]["all_patches"]["r2"] is not None


def test_the_scores_are_those_of_the_rows_by_class_and_region():
    rows = make_rows(seed=5)
    held_out = ~rows.train
    generator = np.random.default_rng(6)
    y = rows.internal[held_out] + 3.0                         # a mean far from zero
    predicted = y + generator.normal(size=y.shape) * (1 + rows.cls[held_out])[:, None]
    scores = probe.score(y, predicted, rows.family[held_out], rows.cls[held_out], rows.well[held_out])
    for index, cls in enumerate(("all",) + probe.CLASSES):
        for region in probe.REGIONS:
            chosen = np.ones(len(y), dtype=bool) if cls == "all" else rows.cls[held_out] == index - 1
            if region == "well_region":
                chosen = chosen & rows.well[held_out]
            r2, rmse = direct_r2(y[chosen], predicted[chosen])
            entry = scores[cls][region]
            assert entry["r2"] == pytest.approx(r2, abs=1e-12) and entry["rmse"] == pytest.approx(rmse, rel=1e-12)
            assert entry["rows"] == int(chosen.sum())
            assert entry["families"] == np.unique(rows.family[held_out][chosen]).size
    assert scores["asymmetric"]["all_patches"]["r2"] < -5     # errors three times the spread: kept negative
    # Broken input: scoring every class on all rows would not give the class's own number.
    assert scores["single"]["all_patches"]["r2"] != pytest.approx(scores["all"]["all_patches"]["r2"], abs=1e-3)


def test_the_bootstrap_resamples_families_and_is_deterministic():
    assert (probe.BOOTSTRAP_RESAMPLES, probe.PERCENTILES, probe.PENALTY, probe.WELL_RADIUS_BOHR) == (
        200, (5.0, 95.0), 0.001, 4.0)                         # the brief's numbers
    counts = probe.bootstrap_counts(12, 0)
    assert counts.shape == (200, 12) and (counts.sum(axis=1) == 12).all()
    assert np.array_equal(counts, probe.bootstrap_counts(12, 0))
    assert not np.array_equal(counts, probe.bootstrap_counts(12, 1))
    assert not np.array_equal(counts, probe.bootstrap_counts(12, 0, seed=probe.BOOTSTRAP_SEED + 1))

    # Two validation families of one class: one predicted well, one badly. A resample is one
    # of (good, good), (good, bad) and (bad, bad), so the percentiles are the two families' own
    # scores. Resampling rows instead would leave both percentiles near the pooled score.
    rows = make_rows(n_train_families=0, n_validation_families=2, windows=50)
    cls = np.zeros_like(rows.cls)
    generator = np.random.default_rng(8)
    y = rows.internal
    predicted = y + np.where(rows.family == 0, 0.05, 0.9)[:, None] * generator.normal(size=y.shape)
    scores = probe.score(y, predicted, rows.family, cls, rows.well)
    entry = scores["single"]["all_patches"]
    good, bad = (direct_r2(y[rows.family == index], predicted[rows.family == index])[0] for index in (0, 1))
    assert entry["r2_p95"] == pytest.approx(good, abs=1e-12) and entry["r2_p05"] == pytest.approx(bad, abs=1e-12)
    assert bad < entry["r2"] < good
    assert scores == probe.score(y, predicted, rows.family, cls, rows.well)
    # The draws of a group do not depend on the predictions: a second set of predictions is
    # resampled with the same families.
    other = probe.score(y, y + 0.5, rows.family, cls, rows.well)["single"]["all_patches"]
    assert other["r2_resamples_defined"] == entry["r2_resamples_defined"] == 200


# ---- labels and regions

def test_every_link_is_the_label_of_exactly_one_patch():
    for link in range(127):
        marker = np.zeros((3, 127))
        marker[1, link] = 7.0
        internal, boundary = probe.patch_labels(marker)
        assert internal.shape == (3, 16, 7) and boundary.shape == (3, 15)
        assert np.count_nonzero(internal) + np.count_nonzero(boundary) == 1
        if link % 8 < 7:
            assert internal[1, link // 8, link % 8] == 7.0
        else:
            assert boundary[1, link // 8] == 7.0
    with pytest.raises(ValueError, match="whole patches"):
        probe.patch_labels(np.zeros((3, 128)))                # the 128 points are not 127 links
    with pytest.raises(ValueError, match="whole patches"):
        probe.patch_labels(np.zeros((3, 126)))


def assert_labels_are_the_stored_links(examples: probe.Examples) -> None:
    """The synthetic archives store j_link[frame, link] = frame + link / 1000 on the whole grid."""
    rows = examples.rows
    k = np.repeat(examples.k, 16)
    first = LINK_OFFSET + 8 * rows.patch
    assert np.array_equal(rows.internal, k[:, None] + (first[:, None] + np.arange(7)) / 1000), "internal links"
    has = rows.patch < 15
    assert np.array_equal(rows.boundary[has], k[has] + (first[has] + 7) / 1000), "boundary links"
    assert np.isnan(rows.boundary[~has]).all(), "the last patch has a boundary label"


def test_the_examples_are_the_six_driven_trajectories_at_every_sixteenth_start(examples):
    assert probe.STARTS == tuple(range(8, 633, 16)) and len(probe.STARTS) == 40
    assert probe.DRIVEN == ("T+", "T-", "B+", "B-", "L", "W")
    assert examples.family_ids == ["TRA1", "TRA2", "VAL1"]
    assert len(examples.trajectory_ids) == 18 and not any(name.endswith(".Z") for name in examples.trajectory_ids)
    assert examples.k.size == 18 * 40 and np.array_equal(examples.k[:40], probe.STARTS)
    assert np.array_equal(examples.trajectory, np.repeat(np.arange(18), 40))
    rows = examples.rows
    assert rows.train.size == 18 * 40 * 16 and rows.train.sum() == 12 * 40 * 16
    assert np.array_equal(rows.patch[:32], np.tile(np.arange(16), 2))
    assert np.array_equal(np.unique(rows.cls[rows.family == 2]), [probe.CLASSES.index("symmetric")])
    assert examples.y.dtype == torch.float32 and examples.y.shape == (18, 641, 128)
    assert_labels_are_the_stored_links(examples)
    # Broken inputs: labels one patch along, and labels of the frame before, must be caught.
    slipped = examples._replace(rows=rows._replace(internal=np.roll(rows.internal, 1, axis=0)))
    with pytest.raises(AssertionError, match="internal links"):
        assert_labels_are_the_stored_links(slipped)
    earlier = examples._replace(k=examples.k - 1)
    with pytest.raises(AssertionError, match="internal links"):
        assert_labels_are_the_stored_links(earlier)
    filled = examples._replace(rows=rows._replace(boundary=np.nan_to_num(rows.boundary)))
    with pytest.raises(AssertionError, match="last patch"):
        assert_labels_are_the_stored_links(filled)


def test_the_boundary_link_excludes_the_last_patch(examples):
    counts = probe.row_counts(examples.rows)
    assert counts["train"]["internal"] == 12 * 40 * 16 and counts["train"]["boundary"] == 12 * 40 * 15
    assert counts["validation"]["internal"] == 6 * 40 * 16 and counts["validation"]["boundary"] == 6 * 40 * 15
    generator = np.random.default_rng(2)
    features = {("toy", "newest"): generator.normal(size=(examples.rows.train.size, 5)).astype(np.float32)}
    scores = probe.evaluate(features, examples.rows)["toy"]["newest"]
    assert scores["internal"]["train"]["rows"] == 12 * 40 * 16
    assert scores["boundary"]["train"]["rows"] == 12 * 40 * 15
    assert scores["boundary"]["validation"]["all"]["all_patches"]["rows"] == 6 * 40 * 15
    assert len(scores["boundary"]["validation"]["all"]["all_patches"]["r2_by_link"]) == 1
    # Broken input: a boundary label on the last patch, or none on another, is refused.
    rows = examples.rows
    for broken in (np.nan_to_num(rows.boundary), np.where(rows.patch == 3, np.nan, rows.boundary)):
        with pytest.raises(ValueError, match="every patch but the last"):
            probe.evaluate(features, rows._replace(boundary=broken))


def test_the_well_region_is_the_patches_within_four_bohr_of_the_well_centre(synth):
    x = synth.grid(128)
    single = -2.0 * np.exp(-(x - 0.5) ** 2 / (2 * 1.1**2))
    assert probe.well_centre_bohr(x, single) == pytest.approx(0.5, abs=1e-12)
    centres = x.reshape(16, 8).mean(axis=1)                   # -12.0, -10.4, ..., 12.0
    assert np.array_equal(probe.well_region(x, single), np.abs(centres - 0.5) <= 4.0)
    assert probe.well_region(x, single).sum() == 5
    # Two wells: the centre is weighted by depth times width and lies between them.
    double = -1.0 * np.exp(-(x + 2.0) ** 2 / 2) - 3.0 * np.exp(-(x - 2.0) ** 2 / 2)
    assert probe.well_centre_bohr(x, double) == pytest.approx(1.0, abs=1e-12)
    # A symmetric pair has its centre at zero: the patches at exactly -4 and +4 bohr are inside.
    symmetric = -np.exp(-(x + 1.8) ** 2 / 2) - np.exp(-(x - 1.8) ** 2 / 2)
    assert np.flatnonzero(probe.well_region(x, symmetric)).tolist() == [5, 6, 7, 8, 9, 10]
    with pytest.raises(ValueError, match="nowhere positive"):
        probe.well_centre_bohr(x, -single)
    with pytest.raises(ValueError, match="nowhere positive"):
        probe.well_centre_bohr(x, np.zeros_like(x))


def test_the_examples_mark_the_well_region_of_each_family(examples, synth):
    x = synth.grid(128)
    for index, family in enumerate(synth.FAMILIES[:3]):
        expected = probe.well_region(x, synth.potential(x, family))
        of_family = examples.rows.family == index
        assert np.array_equal(examples.rows.well[of_family], expected[examples.rows.patch[of_family]])
        assert 5 <= expected.sum() <= 6


# ---- families and the seal

class StubSource:
    """A source of many families, to test the choice without writing hundreds of archives."""

    run_id = "stub"

    def __init__(self, n_train: int = 14, n_validation: int = 6) -> None:
        self.asked: list[str] = []
        self.known = {}
        for letter, cls in zip("SDA", probe.CLASSES):
            for split, count, first in (("train", n_train, 100), ("validation", n_validation, 200),
                                        ("test", 3, 300)):
                for number in range(count):
                    self.known[f"V1{letter}{first + number}"] = {"class": cls, "split": split}

    def family_ids(self, split: str) -> tuple[str, ...]:
        self.asked.append(split)
        if split == "test":
            raise data.Sealed("The split 'test' is sealed")
        ids = [family_id for family_id, known in self.known.items() if known["split"] == split]
        random.Random(1).shuffle(ids)                         # not in sorted order
        return tuple(ids)

    def family(self, family_id: str) -> dict:
        if self.known[family_id]["split"] == "test":
            raise data.Sealed(f"Family {family_id} is sealed")
        return dict(self.known[family_id], family_id=family_id)


def test_the_families_are_the_first_twelve_training_and_four_validation_ids_of_each_class():
    stub = StubSource()
    families = probe.probe_families(stub)
    for letter, cls in zip("SDA", probe.CLASSES):
        assert families["train"][cls] == [f"V1{letter}{number}" for number in range(100, 112)]
        assert families["validation"][cls] == [f"V1{letter}{number}" for number in range(200, 204)]
    assert families["per_class"] == {"train": 12, "validation": 4}
    assert stub.asked == ["train", "validation"]              # the sealed split is never asked for
    assert families == probe.probe_families(StubSource())
    assert probe.families_sha256(families) == probe.families_sha256(json.loads(json.dumps(families)))
    assert len(probe.check_families(stub, families)) == 48
    with pytest.raises(ValueError, match="needs 12"):
        probe.probe_families(StubSource(n_train=11))
    # Broken inputs for the check of a saved list: a family under another class or split.
    moved = json.loads(json.dumps(families))
    moved["train"]["single"][0], moved["train"]["symmetric"][0] = (moved["train"]["symmetric"][0],
                                                                   moved["train"]["single"][0])
    with pytest.raises(ValueError, match="is listed as"):
        probe.check_families(stub, moved)
    moved = json.loads(json.dumps(families))
    moved["train"]["single"][0] = moved["validation"]["single"][0]
    with pytest.raises(ValueError, match="is listed as"):
        probe.check_families(stub, moved)


def test_the_families_of_the_stored_source_are_twelve_and_four_of_each_class(official_paths, opened):
    source = data.Source(*official_paths)
    families = probe.probe_families(source)
    for split, count in (("train", 12), ("validation", 4)):
        for cls in probe.CLASSES:
            of_class = sorted(family_id for family_id in source.family_ids(split)
                              if source.family(family_id)["class"] == cls)
            assert families[split][cls] == of_class[:count] and len(of_class) > count
    assert [path for path in opened if path.endswith(".npz")] == []


def test_a_family_of_the_test_split_is_refused_before_any_archive_is_opened(source, opened):
    for split in ("train", "validation"):
        sealed = json.loads(json.dumps(FAMILIES))
        sealed[split]["single"] = sealed[split].get("single", []) + ["TST1"]
        with pytest.raises(data.Sealed):
            probe.load_examples(source, sealed)
        with pytest.raises(data.Sealed):
            probe.run("no-checkpoint-is-read.pt", source, SCALES, sealed)
    assert [path for path in opened if path.endswith(".npz")] == []
    # The same list without the sealed family loads: the refusal above was the seal's.
    assert probe.load_examples(source, {"train": {"single": ["TRA1"]}, "validation": FAMILIES["validation"]}
                               ).family_ids == ["TRA1", "VAL1"]


def test_the_label_check_compares_the_crop_and_refuses_a_sealed_trajectory(source, synth, monkeypatch, opened):
    import v1_independent

    calls = []
    change = {"frame": 0, "link": 0, "by": 0.0, "shift": 0}

    def diagnostics(family_id, sector, variant, drive_id):
        calls.append((family_id, drive_id))
        family = next(f for f in synth.FAMILIES if f.family_id == family_id)
        j_link = np.roll(synth.archive_arrays(family, drive_id)["j_link"], change["shift"], axis=1)
        j_link[change["frame"], change["link"]] += change["by"]
        return {"j_link": j_link}

    monkeypatch.setattr(v1_independent, "diagnostics", diagnostics)
    ids = ["TRA1.1e.g408.B+", "VAL1.1e.g408.L"]
    assert probe.label_check(source, ids) == 0.0 and calls == [("TRA1", "B+"), ("VAL1", "L")]
    for link, expected in ((140, 0.25), (266, 0.25), (139, 0.0), (267, 0.0)):   # the crop is 140 ... 266
        change.update(frame=17, link=link, by=0.25)
        assert probe.label_check(source, ids) == pytest.approx(expected, abs=1e-12)
    change.update(by=0.0, shift=1)                            # the crop one link along
    assert probe.label_check(source, ids) == pytest.approx(0.001, abs=1e-9)
    change.update(shift=0)
    calls.clear()
    with pytest.raises(data.Sealed):
        probe.label_check(source, ["TST1.1e.g408.B+"])
    assert calls == [], "the independent route ran for a sealed trajectory"
    assert not [path for path in opened if "TST1" in path.rsplit("/", 1)[-1]]


# ---- features and one checkpoint

def test_capturing_activations_leaves_the_forecasts_unchanged(examples):
    model = small_model(dtype=torch.float64).eval()
    window = probe.losses.gather(examples.y.double(), examples.u.double(), examples.v0.double(),
                                 torch.arange(18), torch.tensor(probe.STARTS[:18]))
    call = (window.y_hist, window.u_hist, window.v0, window.u_future[:, :7])
    capture: dict = {}
    with torch.no_grad():
        plain, captured = model(*call), model(*call, capture)
    assert set(probe.measurement_points(SMALL)) | {"tokens"} <= set(capture)
    assert float((plain - captured).abs().max()) < 1e-12 and float(plain.abs().max()) > 1e-3
    _, difference = probe.extract(small_model(), examples)
    assert 0.0 <= difference < 1e-4                            # float32, scaled units

    class Moved(Model):
        """Broken on purpose: its forecasts move by a half when activations are captured."""

        def forward(self, *args):
            out = super().forward(*args)
            return out + 0.5 if len(args) == 5 and args[4] is not None else out

    torch.manual_seed(0)
    moved = Moved(SMALL, SCALES, torch.as_tensor(examples.x_bohr))
    assert probe.extract(moved, examples)[1] == pytest.approx(0.5, abs=1e-4)


def test_the_features_are_the_tokens_of_the_patch_on_the_newest_and_the_oldest_row(examples):
    model = small_model()
    assert probe.measurement_points(SMALL) == ("embed", "block0.after_attention", "block0.after_mlp",
                                               "block1.after_attention", "block1.after_mlp")
    assert len(probe.measurement_points(Config())) == 9
    features, _ = probe.extract(model, examples, batch_windows=50)
    assert set(features) == ({(point, row) for point in probe.measurement_points(SMALL)
                              for row in ("newest", "oldest")}
                             | {("raw_newest_token", "input"), ("raw_history", "input")})
    windows = np.array([0, 49, 50, 333, 719])                 # across the batches of 50
    window = probe.losses.gather(examples.y, examples.u, examples.v0,
                                 torch.as_tensor(examples.trajectory[windows]), torch.as_tensor(examples.k[windows]))
    capture: dict = {}
    with torch.no_grad():
        model(window.y_hist, window.u_hist, window.v0, window.u_future[:, :7], capture)

    def assert_rows(shift: int = 0) -> None:
        for position, w in enumerate(windows):
            for patch in (0, 6, 15):
                row = w * 16 + patch
                for point in probe.measurement_points(SMALL):
                    stream = capture[point][position].numpy()
                    assert np.allclose(features[(point, "newest")][row], stream[7 * 16 + patch + shift],
                                       atol=1e-6), "newest row"
                    assert np.allclose(features[(point, "oldest")][row], stream[patch + shift], atol=1e-6), "oldest row"
                tokens = capture["tokens"][position].numpy()
                assert np.array_equal(features[("raw_newest_token", "input")][row], tokens[7 * 16 + patch])
                history = features[("raw_history", "input")][row].reshape(8, 28)
                assert np.array_equal(history, tokens[patch::16])
                assert np.allclose(history[:, 25], (np.arange(8) - 7) * 0.05)     # tau, oldest first
                # The newest token holds y[k] of the patch: the response at the label's frame.
                trajectory, k = examples.trajectory[w], examples.k[w]
                y_k = examples.y[trajectory, k, 8 * patch: 8 * patch + 8].numpy() / np.float32(SCALES["y_rms"])
                assert np.allclose(history[7, :8], y_k, rtol=1e-6)

    assert_rows()
    with pytest.raises(AssertionError, match="newest row"):   # broken: the neighbouring patch
        assert_rows(shift=1)
    assert features[("embed", "newest")].dtype == np.float32
    assert features[("embed", "newest")].shape == (18 * 40 * 16, 16)
    assert features[("raw_history", "input")].shape == (18 * 40 * 16, 224)


def test_run_gives_a_serialisable_record_that_is_the_same_twice(source, examples, checkpoint, tmp_path):
    record = probe.run(checkpoint, source, SCALES, FAMILIES)
    text = json.dumps(record, allow_nan=False)                # no NaN, no NumPy scalar
    assert json.loads(text)["record_version"] == probe.RECORD_VERSION
    assert list(record["scores"]) == list(probe.measurement_points(SMALL))
    assert list(record["controls"]) == ["raw_newest_token", "raw_history"]
    for point in record["scores"].values():
        assert list(point) == ["newest", "oldest"]
        for time_row in point.values():
            assert list(time_row) == ["internal", "boundary"]
            for target in time_row.values():
                assert target["features"] == 16 and set(target) >= {"train", "validation", "shuffled_labels"}
    assert record["controls"]["raw_newest_token"]["internal"]["features"] == 28
    # tau, dx and dt never vary on the newest row; in the history, eight of each.
    assert record["controls"]["raw_newest_token"]["internal"]["features_constant_on_training_rows"] == 3
    assert record["controls"]["raw_history"]["internal"]["features"] == 224
    assert record["controls"]["raw_history"]["internal"]["features_constant_on_training_rows"] == 24
    assert record["rows"]["train"] == {"families": 2, "internal": 7680, "boundary": 7200,
                                       "internal_well_region": 12 * 40 * 5, "boundary_well_region": 12 * 40 * 5,
                                       "internal_by_class": {"single": 3840, "symmetric": 0, "asymmetric": 3840}}
    assert record["rows"]["validation"]["internal"] == 3840 and record["windows"] == 720
    validation = record["scores"]["embed"]["newest"]["internal"]["validation"]
    assert validation["symmetric"]["all_patches"]["rows"] == 3840 and validation["symmetric"]["all_patches"]["families"] == 1
    assert validation["single"]["all_patches"] == {
        "r2": None, "rmse": None, "r2_p05": None, "r2_p95": None, "rmse_p05": None, "rmse_p95": None,
        "r2_by_link": [None] * 7, "r2_resamples_defined": 0, "rows": 0, "families": 0}
    assert validation["all"]["well_region"]["rows"] == 6 * 40 * 6
    assert record["checkpoint"]["file"] == "initial.pt" and record["checkpoint"]["epoch"] == 0
    assert record["checkpoint"]["sha256"] == probe.sha256_file(checkpoint)
    assert record["families"] == FAMILIES and record["protocol"]["penalty"] == 0.001
    assert record["protocol"]["starts"] == list(probe.STARTS)
    assert record["environment"]["network_precision"] == "torch.float32"

    def measured(document: dict) -> dict:
        return {key: document[key] for key in ("scores", "controls", "rows", "checkpoint", "families_sha256",
                                               "capture_max_abs_difference_scaled")}

    assert measured(probe.run(checkpoint, source, SCALES, FAMILIES)) == measured(record)
    # The examples may be shared between checkpoints, and None takes the checkpoint's scales.
    assert measured(probe.run(checkpoint, None, None, FAMILIES, examples=examples)) == measured(record)
    # Another checkpoint on the same examples: other features, the same rows and labels.
    other = probe.run(save_checkpoint(tmp_path / "epoch-005.pt", small_model(seed=5), epoch=5), None, None,
                      FAMILIES, examples=examples)
    assert other["rows"] == record["rows"] and other["checkpoint"]["epoch"] == 5
    assert other["scores"]["block1.after_mlp"] != record["scores"]["block1.after_mlp"]
    # The raw controls do not pass through the weights.
    assert other["controls"] == record["controls"]
    # Broken inputs: scales that are not the checkpoint's, and examples of another family list.
    with pytest.raises(ValueError, match="not the checkpoint's"):
        probe.run(checkpoint, None, {**SCALES, "u_rms": 0.06}, FAMILIES, examples=examples)
    fewer = {"train": {"single": ["TRA1"]}, "validation": FAMILIES["validation"]}
    with pytest.raises(ValueError, match="not those of the family list"):
        probe.run(checkpoint, None, None, fewer, examples=examples)
    shifted = examples._replace(x_bohr=examples.x_bohr + 0.2)   # the crop one point along
    with pytest.raises(ValueError, match="another grid"):
        probe.run(checkpoint, None, None, FAMILIES, examples=shifted)


def test_a_checkpoint_that_is_not_finite_is_refused(examples, tmp_path):
    model = small_model()
    with torch.no_grad():
        model.blocks[0].mlp_out.weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="The features at .* not finite"):
        probe.run(save_checkpoint(tmp_path / "broken.pt", model), None, None, FAMILIES, examples=examples)


def test_main_writes_the_record_once(source, checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "Source", lambda *args, **kwargs: source)
    monkeypatch.setattr(probe, "probe_families", lambda source: FAMILIES)
    saved = tmp_path / "families.json"
    assert probe.main(["--save-families", str(saved)]) == 0
    assert json.loads(saved.read_text(encoding="utf-8")) == FAMILIES
    with pytest.raises(FileExistsError):
        probe.main(["--save-families", str(saved)])
    out = tmp_path / "probe-initial.json"
    assert probe.main(["--checkpoint", str(checkpoint), "--out", str(out), "--families", str(saved)]) == 0
    written = out.read_text(encoding="utf-8")
    record = json.loads(written)
    assert record["families"] == FAMILIES and len(record["environment"]["code_revision"]) == 40
    assert record["environment"]["torch_threads"] == 4
    with pytest.raises(FileExistsError):
        probe.main(["--checkpoint", str(checkpoint), "--out", str(out)])
    assert out.read_text(encoding="utf-8") == written
    # A saved list that is not the one the source gives now is refused, and nothing is written.
    saved.write_text(json.dumps({**FAMILIES, "train": {"single": ["TRA1"]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="not the family list"):
        probe.main(["--checkpoint", str(checkpoint), "--out", str(tmp_path / "second.json"), "--families", str(saved)])
    assert not (tmp_path / "second.json").exists()
