"""Tests of grouping, split assignment and the leak report against section 6 of brief.md.

The pilot table is written out from section 4 of the brief. Densities are synthetic Gaussians
on the nominal grid. Each leak check is shown a clean case and a planted fault.
"""

import hashlib

import numpy as np
import pytest

import families
import schema
from distance import density_distance

# Section 4: id -> (class, wells as (depth Ha, centre bohr, width bohr)).
PILOT = {
    "S1": ("single", [(2.4, 0.0, 1.10)]),
    "S2": ("single", [(2.8, -0.6, 0.95)]),
    "S3": ("single", [(2.2, 0.5, 1.35)]),
    "S4": ("single", [(3.0, 0.0, 1.50)]),
    "D1": ("symmetric", [(2.0, -1.6, 1.00), (2.0, 1.6, 1.00)]),
    "D2": ("symmetric", [(2.2, -1.9, 1.10), (2.2, 1.9, 1.10)]),
    "D3": ("symmetric", [(2.4, -1.5, 0.95), (2.4, 1.5, 0.95)]),
    "D4": ("symmetric", [(2.1, -2.1, 1.20), (2.1, 2.1, 1.20)]),
    "A1": ("asymmetric", [(2.1, -1.6, 1.00), (1.8, 1.6, 1.10)]),
    "A2": ("asymmetric", [(2.0, -1.9, 1.20), (2.3, 1.9, 1.00)]),
    "A3": ("asymmetric", [(2.5, -1.5, 0.95), (2.1, 1.5, 1.05)]),
    "A4": ("asymmetric", [(2.2, -2.1, 1.15), (1.9, 2.1, 1.20)]),
}
PILOT_BY_CLASS = {name: [family for family, (kind, _) in PILOT.items() if kind == name]
                  for name in ("single", "symmetric", "asymmetric")}


def mirrored(wells):
    return [(depth, -centre, width) for depth, centre, width in wells]


def test_a_potential_its_mirror_image_and_a_reordering_share_a_key():
    wells = PILOT["A1"][1]
    key = families.group_key(wells)
    assert key == "g1:2.1@-1.6~1.0|1.8@1.6~1.1"
    assert families.group_key(mirrored(wells)) == key
    assert families.group_key(wells[::-1]) == key
    assert families.group_key(mirrored(wells)[::-1]) == key
    # A different potential, here A1 with one centre moved by a thousandth of a bohr.
    assert families.group_key([(2.1, -1.6, 1.00), (1.8, 1.601, 1.10)]) != key
    assert families.group_key(PILOT["A2"][1]) != key


def test_keys_of_single_and_symmetric_wells():
    assert families.group_key(PILOT["S1"][1]) == "g1:2.4@0.0~1.1"
    # An off-centre single well and its mirror image: the key names the copy that sorts first.
    assert families.group_key(PILOT["S2"][1]) == "g1:2.8@-0.6~0.95"
    assert families.group_key(PILOT["S3"][1]) == "g1:2.2@-0.5~1.35"
    assert families.group_key([(2.2, -0.5, 1.35)]) == families.group_key(PILOT["S3"][1])
    assert families.group_key(PILOT["D1"][1]) == "g1:2.0@-1.6~1.0|2.0@1.6~1.0"
    assert families.group_key(mirrored(PILOT["D1"][1])) == families.group_key(PILOT["D1"][1])


def test_the_twelve_pilot_potentials_have_twelve_keys():
    keys = {family: families.group_key(wells) for family, (_, wells) in PILOT.items()}
    assert len(set(keys.values())) == 12
    # Broken input: a thirteenth family that is the mirror image of A3 adds no new key.
    assert families.group_key(mirrored(PILOT["A3"][1])) in set(keys.values())


def test_key_identifies_the_function_and_not_the_way_it_was_written():
    key = families.group_key([(2.0, 1.5, 1.1)])
    assert families.group_key([(1.25, 1.5, 1.1), (0.75, 1.5, 1.1)]) == key  # one well in two parts
    assert families.group_key([(2.0, 1.5, 1.1), (0.0, -3.0, 0.7)]) == key   # a well of no depth
    assert families.group_key([(2.0, 1.5 + 2e-16, 1.1)]) == key             # arithmetic noise
    assert families.group_key([(2.0, 0.0, 1.1)]) == families.group_key([(2.0, -0.0, 1.1)])
    assert families.group_key([]) == "g1:flat"
    assert families.group_key([(2.0, 1.5, 1.2)]) != key
    assert families.group_key([(2.1, 1.5, 1.1)]) != key
    for bad in ([(2.0, 0.0, 0.0)], [(2.0, 0.0, -1.0)], [(np.nan, 0.0, 1.0)], [(2.0, np.inf, 1.0)]):
        with pytest.raises(ValueError):
            families.group_key(bad)


def eighty_per_class() -> dict[str, list[str]]:
    return {"single": [f"S{i:03d}" for i in range(1, 81)],
            "symmetric": [f"D{i:03d}" for i in range(1, 81)],
            "asymmetric": [f"A{i:03d}" for i in range(1, 81)]}


def counts_by_class(assignment: dict[str, str], by_class: dict[str, list[str]]) -> dict:
    return {name: tuple(sum(assignment[family] == split for family in ids)
                        for split in ("train", "validation", "test"))
            for name, ids in by_class.items()}


def test_assignment_gives_56_12_12_in_every_class():
    by_class = eighty_per_class()
    assignment = families.assign_splits(by_class)
    assert len(assignment) == 240
    assert counts_by_class(assignment, by_class) == {
        "single": (56, 12, 12), "symmetric": (56, 12, 12), "asymmetric": (56, 12, 12)}
    with pytest.raises(ValueError):
        families.assign_splits({**by_class, "single": by_class["single"][:79]})


def test_assignment_is_reproducible_and_depends_on_the_seed_only():
    by_class = eighty_per_class()
    reference = families.assign_splits(by_class)
    assert families.assign_splits(by_class) == reference
    assert families.assign_splits(by_class, seed=20261214) == reference
    # The order in which the caller lists classes and families does not matter.
    shuffled = {name: by_class[name][::-1] for name in ("asymmetric", "single", "symmetric")}
    assert families.assign_splits(shuffled) == reference
    assert families.assign_splits(by_class, seed=20261215) != reference


def test_assignment_follows_the_brief_spelled_out_a_second_time():
    # "Use sorted family IDs and a seeded NumPy PCG64 permutation per class, seed 20261214,
    # processing single, symmetric and asymmetric in that order."
    by_class = eighty_per_class()
    generator = np.random.Generator(np.random.PCG64(20261214))
    expected = {}
    for name in ("single", "symmetric", "asymmetric"):
        ids = sorted(by_class[name])
        permutation = generator.permutation(80)
        for position, index in enumerate(permutation):
            expected[ids[index]] = ("train" if position < 56 else
                                    "validation" if position < 68 else "test")
    assert families.assign_splits(by_class) == expected

    # Broken reading: a fresh generator for each class gives another assignment.
    restarted = {}
    for name in ("single", "symmetric", "asymmetric"):
        ids = sorted(by_class[name])
        permutation = np.random.Generator(np.random.PCG64(20261214)).permutation(80)
        for position, index in enumerate(permutation):
            restarted[ids[index]] = ("train" if position < 56 else
                                     "validation" if position < 68 else "test")
    assert restarted != expected


def test_test_sets_under_numpy_2_4():
    # Not from the brief: what NumPy 2.4.6 returns for this seed, taken from NumPy directly.
    # NumPy does not promise the same stream in later releases. If this fails after an
    # upgrade, the saved assignment is still the record and must not be regenerated.
    assignment = families.assign_splits(eighty_per_class())
    numbers = {"S": [3, 4, 17, 20, 25, 38, 48, 50, 52, 63, 69, 80],
               "D": [13, 15, 20, 21, 22, 25, 29, 32, 39, 44, 77, 78],
               "A": [3, 9, 25, 34, 37, 45, 50, 61, 70, 76, 78, 80]}
    for letter, expected in numbers.items():
        found = sorted(int(family[1:]) for family, split in assignment.items()
                       if family[0] == letter and split == "test")
        assert found == expected


def test_sorting_is_by_code_point():
    # "S10" sorts before "S2". Renaming S002...S009 without their zeros must therefore change
    # which family lands at which position.
    by_class = eighty_per_class()
    renamed = {**by_class, "single": [f"S{i}" for i in range(1, 81)]}
    padded = families.assign_splits(by_class)
    plain = families.assign_splits(renamed)
    assert [plain[f"S{i}"] for i in range(1, 81)] != [padded[f"S{i:03d}"] for i in range(1, 81)]
    assert counts_by_class(plain, renamed)["single"] == (56, 12, 12)


def test_a_planted_mirror_pair_stays_together():
    by_class = eighty_per_class()
    ungrouped = families.assign_splits(by_class)
    # Pick two asymmetric families that the ungrouped assignment separates.
    in_train = next(f for f in by_class["asymmetric"] if ungrouped[f] == "train")
    in_test = next(f for f in by_class["asymmetric"] if ungrouped[f] == "test")
    wells = {family: [(2.0 + 0.001 * i, -1.5, 1.0), (1.7, 1.5, 1.1)]
             for i, family in enumerate(f for ids in by_class.values() for f in ids)}
    wells[in_test] = mirrored(wells[in_train])
    group_of = {family: families.group_key(w) for family, w in wells.items()}
    assert group_of[in_train] == group_of[in_test]
    assert len(set(group_of.values())) == 239

    grouped = families.assign_splits(by_class, group_of=group_of)
    assert grouped[in_train] == grouped[in_test]
    assert counts_by_class(grouped, by_class)["asymmetric"] == (56, 12, 12)
    # The other two classes are drawn before this one and are untouched by the pairing.
    assert all(grouped[f] == ungrouped[f] for f in by_class["single"] + by_class["symmetric"])
    # Broken input: without the group keys the pair is divided.
    assert ungrouped[in_train] != ungrouped[in_test]


def test_every_group_stays_together_when_many_are_planted():
    by_class = eighty_per_class()
    # Forty mirror pairs in the asymmetric class: A001 with A041, A002 with A042, ...
    group_of = {family: family for ids in by_class.values() for family in ids}
    for i in range(1, 41):
        group_of[f"A{i + 40:03d}"] = group_of[f"A{i:03d}"]
    assignment = families.assign_splits(by_class, group_of=group_of)
    assert all(assignment[f"A{i:03d}"] == assignment[f"A{i + 40:03d}"] for i in range(1, 41))
    assert counts_by_class(assignment, by_class)["asymmetric"] == (56, 12, 12)


def test_a_pair_that_meets_a_split_with_one_place_left_goes_whole_to_the_next():
    by_class = eighty_per_class()
    ids = sorted(by_class["single"])
    order = [ids[i] for i in np.random.Generator(np.random.PCG64(20261214)).permutation(80)]
    # Pair the family at position 55, the last train place, with one further down the order.
    first, second, next_single = order[55], order[60], order[56]
    ungrouped = families.assign_splits(by_class)
    assert (ungrouped[first], ungrouped[second], ungrouped[next_single]) == (
        "train", "validation", "validation")
    group_of = {family: family for members in by_class.values() for family in members}
    group_of[second] = group_of[first]
    grouped = families.assign_splits(by_class, group_of=group_of)
    # Train has room for one, so the pair goes to validation and the next single fills train.
    assert (grouped[first], grouped[second], grouped[next_single]) == (
        "validation", "validation", "train")
    assert counts_by_class(grouped, by_class)["single"] == (56, 12, 12)


def test_a_group_that_spans_two_classes_stays_together():
    by_class = eighty_per_class()
    ungrouped = families.assign_splits(by_class)
    single = next(f for f in by_class["single"] if ungrouped[f] == "validation")
    other = next(f for f in by_class["asymmetric"] if ungrouped[f] == "train")
    group_of = {family: family for ids in by_class.values() for family in ids}
    group_of[other] = group_of[single]
    grouped = families.assign_splits(by_class, group_of=group_of)
    assert grouped[single] == grouped[other] == "validation"
    assert counts_by_class(grouped, by_class)["asymmetric"] == (56, 12, 12)


def test_assignment_refuses_what_it_cannot_do_faithfully():
    small = {"single": ["S1", "S2", "S3", "S4"], "symmetric": ["D1", "D2", "D3", "D4"],
             "asymmetric": ["A1", "A2", "A3", "A4"]}
    assert counts_by_class(families.assign_splits(small, counts=(2, 1, 1)), small) == {
        "single": (2, 1, 1), "symmetric": (2, 1, 1), "asymmetric": (2, 1, 1)}
    solo = {family: family for ids in small.values() for family in ids}
    # A group of three cannot fit in a split of two: the counts and the grouping conflict.
    with pytest.raises(ValueError, match="cannot be met"):
        families.assign_splits(small, counts=(2, 1, 1),
                               group_of=solo | {"A1": "g", "A2": "g", "A3": "g"})
    with pytest.raises(ValueError, match="without a group key"):
        families.assign_splits(small, counts=(2, 1, 1), group_of={"S1": "g"})
    with pytest.raises(ValueError):
        families.assign_splits({**small, "single": ["S1", "S2", "S3", "s4"]}, counts=(2, 1, 1))
    with pytest.raises(ValueError):
        families.assign_splits({**small, "symmetric": ["S1", "D2", "D3", "D4"]}, counts=(2, 1, 1))
    with pytest.raises(ValueError):
        families.assign_splits({"single": small["single"]}, counts=(2, 1, 1))


def test_dry_pilot_partition_on_the_twelve_pilot_families():
    # "rows 1 and 2 of each class for training, 3 for validation and 4 for test"
    assert families.dry_pilot_partition(PILOT_BY_CLASS) == {
        "S1": "train", "S2": "train", "S3": "validation", "S4": "test",
        "D1": "train", "D2": "train", "D3": "validation", "D4": "test",
        "A1": "train", "A2": "train", "A3": "validation", "A4": "test"}
    with pytest.raises(ValueError):
        families.dry_pilot_partition({**PILOT_BY_CLASS, "single": ["S1", "S2", "S3"]})
    with pytest.raises(ValueError):
        families.dry_pilot_partition({"single": PILOT_BY_CLASS["single"]})


def test_mirror_distance_by_hand():
    a = np.array([1.0, 2.0, 3.0])
    # Reversed, b equals a. Direct: 0.1 * (2 + 0 + 2) / (2 * 2) = 0.1.
    assert density_distance(a, np.array([3.0, 2.0, 1.0]), 0.1, 2) == pytest.approx(0.1, abs=1e-16)
    assert families.mirror_distance(a, np.array([3.0, 2.0, 1.0]), 0.1, 2) == 0.0
    # Direct: 0.1 * (0.5 + 0 + 2) / 4 = 0.0625. Reversed b is (1, 2, 1.5): 0.1 * 1.5 / 4 = 0.0375.
    b = np.array([1.5, 2.0, 1.0])
    assert families.mirror_distance(a, b, 0.1, 2) == pytest.approx(0.0375, abs=1e-16)
    assert families.mirror_distance(b, a, 0.1, 2) == pytest.approx(0.0375, abs=1e-16)
    # Direct is the smaller one here: 0.1 * 0.2 / 4 against 0.1 * (2 + 0 + 1.8) / 4.
    c = np.array([1.0, 2.0, 3.2])
    assert families.mirror_distance(a, c, 0.1, 2) == pytest.approx(0.005, abs=1e-16)
    with pytest.raises(ValueError):
        families.mirror_distance(a, np.ones(4), 0.1, 2)


# The nominal grid of section 2: 128 points, x[i] = (i - 63.5) * 0.2 bohr.
X_BOHR = (np.arange(128) - 63.5) * 0.2
CENTRES_BOHR = {"F1": -5.0, "F2": -3.2, "F3": -1.4, "F4": 0.6, "F5": 2.3, "F6": 4.1}
CLEAN_SPLITS = {"F1": "train", "F2": "train", "F3": "validation", "F4": "validation",
                "F5": "test", "F6": "test"}


def density(centre_bohr: float, sector: str, x: np.ndarray = X_BOHR) -> np.ndarray:
    """A unit-width Gaussian that integrates to the sector's electron count on the grid."""
    shape = np.exp(-((x - centre_bohr) ** 2) / 2)
    return schema.N_ELECTRONS[sector] * shape / ((x[1] - x[0]) * shape.sum())


def entry(family: str, split: str | None, centre_bohr: float, sector: str = "2e", *,
          variant: str = "nom", drive: str = "Z", n0: np.ndarray | None = None,
          x: np.ndarray = X_BOHR, **extra) -> dict:
    system_id = f"{family}.{sector}.{variant}"
    return {"family_id": family, "system_id": system_id, "sector": sector, "split": split,
            "file_sha256": hashlib.sha256(f"{system_id}.{drive}".encode()).hexdigest(),
            "group": f"g1:2.0@{centre_bohr}~1.0", "x": x,
            "n0": density(centre_bohr, sector, x) if n0 is None else n0, **extra}


def clean_entries() -> list[dict]:
    return [entry(family, CLEAN_SPLITS[family], centre, sector)
            for family, centre in CENTRES_BOHR.items() for sector in ("1e", "2e")]


def regenerated(n0: np.ndarray) -> np.ndarray:
    """The same density as a second solve would return it: equal to about one part in 1e9."""
    noise = np.random.default_rng(7).standard_normal(n0.size)
    return n0 * (1 + 1e-9 * noise)


def test_leak_report_is_clean_for_well_separated_systems():
    report = families.leak_report(clean_entries())
    assert report["ok"] is True and report["review_required"] is False
    assert report["overlap"] == [] and report["duplicates"] == [] and report["review"] == []
    assert report["asymmetric_grids"] == [] and report["n_entries"] == 12
    assert report["not_compared"] == {
        "n_pairs": 0, "reason": "Initial densities on different grids are not compared."}
    # Three pairs of splits in each of two sectors, two systems against two each time.
    assert [(c["sector"], c["partitions"], c["n_pairs"]) for c in report["comparisons"]] == [
        (sector, list(pair), 4) for sector in ("1e", "2e")
        for pair in (("train", "validation"), ("train", "test"), ("validation", "test"))]
    assert all(c["min_distance"] > 1e-3 and c["n_points"] == 128 for c in report["comparisons"])
    assert (report["duplicate_tol"], report["review_tol"]) == (1e-6, 1e-3)


def test_leak_report_minima_by_hand():
    # One electron on four points, dx = 0.2: each density is a single cell of height 5.
    x = np.array([-0.3, -0.1, 0.1, 0.3])
    cells = {"F1": [5.0, 0.0, 0.0, 0.0], "F2": [0.0, 5.0, 0.0, 0.0], "F3": [0.0, 0.0, 0.0, 5.0]}
    splits = {"F1": "train", "F2": "validation", "F3": "test"}
    report = families.leak_report([entry(f, splits[f], i, "1e", x=x, n0=np.array(cells[f]))
                                   for i, f in enumerate(cells)])
    minima = {tuple(c["partitions"]): c["min_distance"] for c in report["comparisons"]}
    # F1 against F2: disjoint either way, D = 0.2 * 10 / 2 = 1. F1 against F3: F3 reversed is
    # F1, D = 0. F2 against F3: disjoint either way. The spacing is read from x, so the ones
    # are exact only to rounding.
    assert minima == pytest.approx({("train", "validation"): 1.0, ("train", "test"): 0.0,
                                    ("validation", "test"): 1.0}, abs=1e-15)
    assert {tuple(c["partitions"]): c["closest"]["mirrored"] for c in report["comparisons"]} == {
        ("train", "validation"): False, ("train", "test"): True, ("validation", "test"): False}
    assert [(d["a"]["system_id"], d["b"]["system_id"]) for d in report["duplicates"]] == [
        ("F1.1e.nom", "F3.1e.nom")]
    assert report["ok"] is False


def test_detects_a_shared_family_id_across_splits():
    entries = clean_entries()
    moved = next(e for e in entries if e["system_id"] == "F1.1e.nom")
    moved["split"] = "test"
    report = families.leak_report(entries)
    assert report["ok"] is False
    assert {"kind": "family_id", "value": "F1", "partitions": ["test", "train"],
            "system_ids": ["F1.1e.nom", "F1.2e.nom"]} in report["overlap"]
    # The two systems are in different sectors, so only the identifiers can show this.
    assert report["duplicates"] == []


def test_detects_a_shared_file_hash():
    entries = clean_entries()
    first = next(e for e in entries if e["system_id"] == "F2.2e.nom")
    second = next(e for e in entries if e["system_id"] == "F5.2e.nom")
    second["file_sha256"] = first["file_sha256"]
    report = families.leak_report(entries)
    assert report["ok"] is False
    assert report["overlap"] == [{
        "kind": "file_sha256", "value": first["file_sha256"], "partitions": ["test", "train"],
        "system_ids": ["F2.2e.nom", "F5.2e.nom"]}]


def test_detects_a_regenerated_duplicate_with_a_new_id_and_a_new_hash():
    original = density(CENTRES_BOHR["F1"], "2e")
    copy = entry("F9", "test", 9.9, "2e", n0=regenerated(original))
    assert not np.array_equal(copy["n0"], original)
    report = families.leak_report(clean_entries() + [copy])
    # Every identifier is new, so the identifier checks pass. Only the content shows it.
    assert report["overlap"] == []
    assert report["ok"] is False and len(report["duplicates"]) == 1
    found = report["duplicates"][0]
    assert (found["a"], found["b"]) == (
        {"partition": "train", "family_id": "F1", "system_id": "F1.2e.nom"},
        {"partition": "test", "family_id": "F9", "system_id": "F9.2e.nom"})
    assert found["distance"] <= 1e-6 and found["mirrored"] is False and found["sector"] == "2e"


def test_detects_a_mirror_image_duplicate():
    original = density(CENTRES_BOHR["F2"], "1e")
    copy = entry("F9", "validation", 9.9, "1e", n0=regenerated(original)[::-1])
    assert density_distance(copy["n0"], original, 0.2, 1) > 0.9  # far apart as stored
    report = families.leak_report(clean_entries() + [copy])
    assert report["overlap"] == [] and report["ok"] is False
    assert [(d["a"]["system_id"], d["b"]["system_id"], d["mirrored"])
            for d in report["duplicates"]] == [("F2.1e.nom", "F9.1e.nom", True)]
    assert report["duplicates"][0]["distance"] <= 1e-6


def test_lists_a_near_duplicate_for_review():
    # A density 5e-4 of the way from F1 to F2. D(F1, F2) is about 0.63, so D is about 3e-4.
    f1, f2 = density(CENTRES_BOHR["F1"], "2e"), density(CENTRES_BOHR["F2"], "2e")
    near = entry("F9", "test", 9.9, "2e", n0=(1 - 5e-4) * f1 + 5e-4 * f2)
    report = families.leak_report(clean_entries() + [near])
    assert report["duplicates"] == [] and report["ok"] is True
    assert report["review_required"] is True and len(report["review"]) == 1
    found = report["review"][0]
    assert (found["a"]["system_id"], found["b"]["system_id"]) == ("F1.2e.nom", "F9.2e.nom")
    assert 1e-6 < found["distance"] <= 1e-3
    assert found["distance"] == pytest.approx(5e-4 * float(density_distance(f1, f2, 0.2, 2)))
    # The same pair is a duplicate under a looser duplicate threshold, and nothing under a
    # tighter review threshold.
    looser = families.leak_report(clean_entries() + [near], duplicate_tol=1e-3)
    assert len(looser["duplicates"]) == 1 and looser["review"] == []
    assert families.leak_report(clean_entries() + [near], review_tol=1e-4)["review"] == []


def test_detects_a_family_split_across_partitions():
    # The drives of one system divided between train and validation.
    entries = clean_entries() + [entry("F1", "validation", CENTRES_BOHR["F1"], "2e", drive="B+")]
    report = families.leak_report(entries)
    assert report["ok"] is False
    kinds = {(o["kind"], o["value"]): o["partitions"] for o in report["overlap"]}
    assert kinds == {("family_id", "F1"): ["train", "validation"],
                     ("system_id", "F1.2e.nom"): ["train", "validation"],
                     ("group", "g1:2.0@-5.0~1.0"): ["train", "validation"]}
    assert [(d["a"]["system_id"], d["b"]["system_id"], d["distance"])
            for d in report["duplicates"]] == [("F1.2e.nom", "F1.2e.nom", 0.0)]


def test_detects_a_group_split_across_partitions():
    # Two family IDs for one potential and its mirror image, in different splits.
    twin = entry("F9", "test", CENTRES_BOHR["F3"], "2e",
                 n0=density(-CENTRES_BOHR["F3"], "2e"))
    report = families.leak_report(clean_entries() + [twin])
    assert {"kind": "group", "value": "g1:2.0@-1.4~1.0", "partitions": ["test", "validation"],
            "system_ids": ["F3.1e.nom", "F3.2e.nom", "F9.2e.nom"]} in report["overlap"]
    assert len(report["duplicates"]) == 1 and report["duplicates"][0]["mirrored"] is True


def test_compares_every_split_against_pilot_families():
    pilot = entry("P1", None, -2.2, "2e", pilot=True)
    echo = entry("F9", "test", 9.9, "2e", n0=regenerated(pilot["n0"])[::-1])
    report = families.leak_report(clean_entries() + [pilot, echo])
    assert report["ok"] is False and report["overlap"] == []
    assert [(d["a"], d["b"]["system_id"], d["mirrored"]) for d in report["duplicates"]] == [
        ({"partition": "pilot", "family_id": "P1", "system_id": "P1.2e.nom"}, "F9.2e.nom", True)]
    assert [c["partitions"] for c in report["comparisons"] if c["sector"] == "2e"] == [
        ["train", "validation"], ["train", "test"], ["validation", "test"],
        ["pilot", "train"], ["pilot", "validation"], ["pilot", "test"]]
    # A pilot family reused under its own ID is caught by the identifiers.
    reused = entry("P1", "train", -2.2, "1e")
    overlap = families.leak_report(clean_entries() + [pilot, reused])["overlap"]
    assert {"kind": "family_id", "value": "P1", "partitions": ["train", "pilot"],
            "system_ids": ["P1.1e.nom", "P1.2e.nom"]} in overlap
    with pytest.raises(ValueError):
        families.leak_report([entry("F1", None, 0.0)])  # no split and not a pilot family


def test_the_pilot_dry_partition_is_compared_split_against_split():
    # In the pilot every family is a pilot family and carries a dry split.
    entries = [dict(item, pilot=True) for item in clean_entries()]
    assert families.leak_report(entries)["ok"] is True
    entries.append(entry("F9", "test", 9.9, "2e", pilot=True,
                         n0=regenerated(density(CENTRES_BOHR["F1"], "2e"))))
    report = families.leak_report(entries)
    assert report["ok"] is False
    assert [d["a"]["partition"] + "/" + d["b"]["partition"] for d in report["duplicates"]] == [
        "train/test"]


def test_sectors_are_never_compared_with_each_other():
    # The same shape at both electron counts, in different splits: two different systems.
    entries = [entry("F1", "train", 1.0, "1e"),
               entry("F9", "test", 1.0, "2e", n0=density(1.0, "1e"))]
    report = families.leak_report(entries)
    assert report["duplicates"] == [] and report["comparisons"] == []
    # Broken input: put them in one sector and the duplicate is found.
    entries[1] = entry("F9", "test", 1.0, "1e")
    assert len(families.leak_report(entries)["duplicates"]) == 1


def test_one_comparison_per_system_however_many_trajectories_carry_it():
    entries = [entry(family, CLEAN_SPLITS[family], centre, "2e", drive=drive)
               for family, centre in CENTRES_BOHR.items()
               for drive in ("Z", "T+", "T-", "B+", "B-", "L", "W")]
    report = families.leak_report(entries)
    assert report["n_entries"] == 42 and report["ok"] is True
    assert [c["n_pairs"] for c in report["comparisons"]] == [4, 4, 4]


def test_a_second_initial_density_under_one_system_id_cannot_hide():
    # Two entries of the training system F1.2e.nom. The second carries the density of the
    # test system F5, as a mislabelled trajectory would.
    stowaway = entry("F1", "train", CENTRES_BOHR["F1"], "2e", drive="T+",
                     n0=regenerated(density(CENTRES_BOHR["F5"], "2e")))
    report = families.leak_report(clean_entries() + [stowaway])
    assert [(d["a"]["system_id"], d["b"]["system_id"]) for d in report["duplicates"]] == [
        ("F1.2e.nom", "F5.2e.nom")]
    # Three distinct densities on the train side now meet two on each other side.
    assert [c["n_pairs"] for c in report["comparisons"] if c["sector"] == "2e"] == [6, 6, 4]


def test_initial_densities_on_different_grids_are_not_compared_and_the_report_says_so():
    # The wider box of section 4: 168 points at the same spacing.
    x_wide = (np.arange(168) - 83.5) * 0.2
    wide = entry("F9", "test", CENTRES_BOHR["F1"], "2e", variant="wide", x=x_wide)
    report = families.leak_report(clean_entries() + [wide])
    # F9 is F1 on another grid. It meets two train and two validation systems of its sector,
    # and none of the four pairs can be compared.
    assert report["not_compared"] == {
        "n_pairs": 4, "reason": "Initial densities on different grids are not compared."}
    assert report["duplicates"] == []
    assert all(c["n_points"] == 128 for c in report["comparisons"])
    # Broken input: on the common grid the same system is found at once.
    same_grid = entry("F9", "test", CENTRES_BOHR["F1"], "2e")
    found = families.leak_report(clean_entries() + [same_grid])
    assert found["not_compared"]["n_pairs"] == 0 and len(found["duplicates"]) == 1


def test_a_grid_that_is_not_symmetric_about_zero_is_reported():
    shifted = entry("F9", "test", 9.9, "2e", x=X_BOHR + 0.1,
                    n0=density(CENTRES_BOHR["F1"], "2e"))
    report = families.leak_report(clean_entries() + [shifted])
    assert report["asymmetric_grids"] == ["F9.2e.nom"] and report["ok"] is False


def test_leak_report_refuses_malformed_entries():
    good = entry("F1", "train", 0.0)
    for changes in ({"split": "holdout"}, {"sector": "3e"}, {"n0": np.ones(5)},
                    {"n0": np.full(128, np.nan)}):
        with pytest.raises(ValueError):
            families.leak_report([dict(good, **changes)])
    with pytest.raises(KeyError):
        families.leak_report([{key: value for key, value in good.items() if key != "group"}])
    with pytest.raises(ValueError):
        families.leak_report([good], duplicate_tol=1e-2, review_tol=1e-3)
