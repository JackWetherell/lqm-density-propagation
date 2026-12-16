"""Tests of the Dataset v1 sampling law and its frozen table (v1_protocol.md, sections 2 and 3)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

import families
import recipes
import schema
import v1_sampling


@pytest.fixture(scope="module")
def frozen() -> tuple[list[v1_sampling.Row], dict[str, str]]:
    return v1_sampling.read_table(recipes.V1_TABLE)


def test_the_frozen_table_is_what_the_law_draws(frozen):
    # NumPy does not promise one stream for ever. If this fails after an upgrade, the table
    # stands and the protocol names the NumPy version that drew it.
    rows, rejected = v1_sampling.draw(v1_sampling.pilot_groups())
    assert rows == frozen[0], f"redrawn under NumPy {np.__version__}"
    assert rejected == []
    assert v1_sampling.table_text(rows, v1_sampling.splits(rows)) == recipes.V1_TABLE.read_text(
        encoding="utf-8")


def test_the_table_holds_80_families_of_each_class_with_the_briefs_split(frozen):
    rows, split_of = frozen
    assert Counter(row.cls for row in rows) == {cls: 80 for cls in families.CLASS_ORDER}
    assert Counter((row.cls, split_of[row.family_id]) for row in rows) == {
        (cls, split): count for cls in families.CLASS_ORDER
        for split, count in zip(families.SPLITS, (56, 12, 12))}
    assert split_of == v1_sampling.splits(rows)
    for row in rows:
        assert schema.FAMILY_RE.fullmatch(row.family_id)
        assert row.family_id.startswith(v1_sampling.ID_PREFIX[row.cls])
    assert len({row.family_id for row in rows}) == 240


def test_every_value_is_inside_its_range_and_on_its_lattice(frozen):
    for row in frozen[0]:
        ranges = v1_sampling.RANGES[row.cls]
        assert len(row.wells) == (1 if row.cls == "single" else 2)
        for index, (depth, centre, width) in enumerate(row.wells):
            # A double well has its first well left of zero and its second right of it.
            distance = centre if row.cls == "single" else (-centre if index == 0 else centre)
            for name, value in (("A", depth), ("c", distance), ("w", width)):
                lattice = ranges[name]
                units = round(value * lattice.per_unit)
                assert units / lattice.per_unit == value, (row.family_id, name, value)
                assert lattice.low <= units <= lattice.high, (row.family_id, name, value)
        tilt = round(row.tilt_ha_per_bohr * 1000)
        assert tilt / 1000 == row.tilt_ha_per_bohr and 20 <= tilt <= 50
        assert row.pulse_intervals % 4 == 0 and 8 <= row.pulse_intervals <= 40
        assert row.second_pulse_start % 4 == 0 and 120 <= row.second_pulse_start <= 240


def test_classes_are_what_their_names_say(frozen):
    for row in frozen[0]:
        if row.cls == "single":
            continue
        (a1, c1, w1), (a2, c2, w2) = row.wells
        mirrored = (a1, -c1, w1) == (a2, c2, w2)
        assert mirrored == (row.cls == "symmetric"), row.family_id
        assert c1 < 0 < c2


def test_no_potential_is_drawn_twice_or_taken_from_the_pilot(frozen):
    groups = [families.group_key(row.wells) for row in frozen[0]]
    assert len(set(groups)) == 240
    assert not set(groups) & set(v1_sampling.pilot_groups())


def test_a_taken_potential_is_rejected_and_reported(frozen):
    first = frozen[0][0]
    taken = families.group_key(first.wells)
    rows, rejected = v1_sampling.draw([taken, *v1_sampling.pilot_groups()])
    assert rejected == [{"class": "single", "wells": first.wells,
                         "reason": "its potential is already taken, up to reflection"}]
    assert len(rows) == 240 and taken not in {families.group_key(row.wells) for row in rows}
    # The mirror image of a taken potential is the same potential.
    depth, centre, width = first.wells[0]
    _, rejected = v1_sampling.draw([families.group_key([(depth, -centre, width)])])
    assert [item["wells"] for item in rejected] == [first.wells]


def test_another_seed_draws_another_table(frozen):
    rows, _ = v1_sampling.draw(v1_sampling.pilot_groups(), seed=v1_sampling.SEED + 1)
    assert len(rows) == 240 and rows != frozen[0]


def test_the_table_reads_back_as_written(frozen, tmp_path):
    rows, split_of = frozen
    path = tmp_path / "table.csv"
    path.write_text(v1_sampling.table_text(rows, split_of), encoding="utf-8")
    assert v1_sampling.read_table(path) == (rows, split_of)
    assert path.read_bytes() == recipes.V1_TABLE.read_bytes()


@pytest.mark.parametrize("damage, message", [
    (lambda text: text.replace("id,class", "ID,class", 1), "first line"),
    (lambda text: text + text.splitlines()[1] + "\n", "listed twice"),
    (lambda text: text.replace(",train\n", "\n", 1), "cells"),
])
def test_a_damaged_table_is_refused(frozen, tmp_path, damage, message):
    path = tmp_path / "table.csv"
    path.write_text(damage(recipes.V1_TABLE.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        v1_sampling.read_table(path)


def test_writing_never_replaces_a_frozen_table(tmp_path):
    path = tmp_path / "table.csv"
    assert v1_sampling.main(["--out", str(path)]) == 0
    assert path.read_bytes() == recipes.V1_TABLE.read_bytes()
    with pytest.raises(FileExistsError):
        v1_sampling.main(["--out", str(path)])


def test_the_recipes_hold_the_table(frozen):
    rows, _ = frozen
    assert list(recipes.V1_FAMILIES) == [row.family_id for row in rows]
    for row in rows:
        assert tuple(recipes.V1_FAMILIES[row.family_id]) == tuple(row)
        assert recipes.family_of(row.family_id) is recipes.V1_FAMILIES[row.family_id]
