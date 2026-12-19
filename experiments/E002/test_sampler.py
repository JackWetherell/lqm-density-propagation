"""Tests of the E002b sampler, on synthetic stacks in memory. No archive is read here.

The group rules and the half weight are checked by content, from the drive and response
arrays of the stack, and not from the sampler's own lists.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import data
import sampler

REVERSALS = {"B+": "T+", "B-": "T-"}


@pytest.fixture(scope="module")
def stack(synth):
    return synth.make_stack(synth.FAMILIES[:3])  # m = 8, 20 and 12


@pytest.fixture(scope="module")
def schedule(stack):
    return sampler.Sampler(stack)


@pytest.fixture(scope="module")
def epoch(schedule):
    return schedule.epoch(0, 42)


def partner(stack, index):
    family = stack["family_index"][index]
    tilt = REVERSALS[stack["drives"][index]]
    return next(other for other in range(len(stack["drives"]))
                if stack["family_index"][other] == family and stack["drives"][other] == tilt)


# ---- counts

def test_the_schedule_of_the_brief():
    assert sampler.PER_DRIVEN == (4, 12, 16, 96) and sum(sampler.PER_DRIVEN) == 128
    assert sampler.PER_UNDRIVEN == 16 and sampler.PER_FAMILY == 784
    assert 168 * sampler.PER_FAMILY == 131_712 == 1029 * 128
    assert sampler.GROUPS == ("rest", "padded", "switch", "general", "undriven")


def test_an_epoch_has_the_counts_of_the_schedule(stack, schedule, epoch):
    trajectory_index, k, weight, group = epoch
    assert isinstance(epoch, tuple) and len(epoch) == 4
    assert schedule.pairs_per_epoch == 3 * 784 == k.size
    assert trajectory_index.dtype == k.dtype == np.int64
    assert weight.dtype == np.float64 and group.dtype == np.int8
    assert np.bincount(stack["family_index"][trajectory_index]).tolist() == [784] * 3
    for index, drive_id in enumerate(stack["drives"]):
        mine = trajectory_index == index
        counts = np.bincount(group[mine], minlength=5).tolist()
        if drive_id == "Z":
            assert counts == [0, 0, 0, 0, 16]
            assert (k[mine] == 0).sum() == 1  # k = 0 once, the rest from 1 ... 631
        else:
            assert counts == [4, 12, 16, 96, 0]


def test_the_ranges_of_the_draws_over_many_epochs(stack, schedule):
    """A range that is one too wide shows up in a few thousand draws: 150 epochs here."""
    undriven = np.array([drive_id == "Z" for drive_id in stack["drives"]])
    seen = {name: set() for name in sampler.GROUPS}
    for number in range(150):
        trajectory_index, k, _, group = schedule.epoch(number, 7)
        mine = undriven[trajectory_index]
        assert (k[mine] == 0).sum() == undriven.sum()  # k = 0 once for each Z and never drawn
        for position, name in enumerate(sampler.GROUPS):
            seen[name].update(np.unique(k[group == position]).tolist())
    assert seen["rest"] == {0} and seen["padded"] == set(range(1, 7))
    assert seen["general"] == set(range(7, 632))
    assert seen["undriven"] == set(range(0, 632))
    eligible = set().union(*(schedule.starts_approaching_a_switch(index).tolist()
                             for index in range(len(stack["drives"]))))
    assert seen["switch"] == eligible


def test_every_group_holds_what_its_name_says(stack, epoch):
    """By content: the rows of the stack decide whether a start belongs to its group."""
    trajectory_index, k, _, group = epoch
    u = stack["u"]
    assert k.min() == 0 and k.max() <= 631
    data.pair_index(k)  # every start is a valid pair
    for i, start, name in zip(trajectory_index, k, np.array(sampler.GROUPS)[group]):
        if name == "rest":
            assert start == 0 and stack["drives"][i] != "Z"
        elif name == "padded":
            assert 1 <= start <= 6
        elif name == "general":
            assert 7 <= start <= 631
        elif name == "undriven":
            assert stack["drives"][i] == "Z" and not u[i].any()
        else:
            assert 7 <= start <= 631
            later = data.pair(stack, int(i), int(start))["u_future"]  # rows k + 1 ... k + 8
            before = np.concatenate([u[i, start: start + 1], later[:-1]])
            assert np.any(later != before, axis=1).any()
    # a padded start has a padded history and a general or switch start has none
    padded = data.pair_index(k).padded
    assert (padded[group == sampler.PADDED] > 0).all() and (padded[group == sampler.REST] == 7).all()
    assert (padded[(group == sampler.GENERAL) | (group == sampler.SWITCH)] == 0).all()


def test_an_epoch_feeds_the_pair_assembler(stack, epoch):
    batch = data.pair_batch(stack, epoch.trajectory_index[:256], epoch.k[:256])
    assert batch["y_hist"].shape == (256, 8, 128) and batch["y_target"].shape == (256, 9, 128)


def test_the_pairs_are_shuffled_across_families(stack, schedule, epoch):
    families = stack["family_index"][epoch.trajectory_index]
    assert len(set(families[:32].tolist())) == 3
    assert (np.diff(epoch.trajectory_index) != 0).mean() > 0.8
    assert (np.diff(families) != 0).mean() > 0.5
    # the groups are mixed too: no run of one group as long as a trajectory's share of it
    longest = max(len(run) for run in "".join(map(str, epoch.group)).split("3"))
    assert longest < 16


# ---- the switches

def brute_force_starts(switches, n_intervals=640):
    return [k for k in range(7, n_intervals - 8) if any(k < s <= k + 8 for s in switches)]


def starts_contract(find):
    """What `switch_starts` owes: the definition of the brief, written out as a loop."""
    for switches in [(8,), (12,), (15,), (16,), (36,), (8, 120, 128), (40, 240, 280), (),
                     (636,), (639,), (3,), (7,)]:
        assert list(find(switches)) == brute_force_starts(switches), switches
    assert list(find((8,))) == [7]
    assert list(find((12,))) == [7, 8, 9, 10, 11]
    assert list(find((36,))) == list(range(28, 36))
    assert list(find((639,))) == [631]  # k <= 631, although 632 ... 638 also precede the switch


def test_the_starts_that_approach_a_switch():
    starts_contract(sampler.switch_starts)


def k_may_equal_s(switches, n_intervals=640):
    """One fault: k <= s <= k + 8, which lets the pair start on the switch."""
    return sorted({k for s in switches for k in range(max(7, s - 8), min(s, 631) + 1)})


def window_one_short(switches, n_intervals=640):
    """One fault: k < s <= k + 7, the rows of one call and not of the pair."""
    return sorted({k for s in switches for k in range(max(7, s - 7), min(s - 1, 631) + 1)})


def padded_starts_too(switches, n_intervals=640):
    """One fault: the bound k >= 7 left out."""
    return sorted({k for s in switches for k in range(max(0, s - 8), min(s - 1, 631) + 1)})


def past_the_last_pair(switches, n_intervals=640):
    """One fault: the bound k <= 631 left out."""
    return sorted({k for s in switches for k in range(max(7, s - 8), s)})


@pytest.mark.parametrize("faulty", [k_may_equal_s, window_one_short, padded_starts_too,
                                    past_the_last_pair])
def test_a_faulty_rule_for_the_switch_starts_fails(faulty):
    with pytest.raises(AssertionError):
        starts_contract(faulty)


def test_switches_come_from_the_stored_drive(stack, schedule):
    assert sampler.switch_rows(np.zeros((640, 4))) == ()
    for index, drive_id in enumerate(stack["drives"]):
        m, q = int(stack["m"][index]), int(stack["q"][index])
        expected = {"Z": ()}.get(drive_id, (m, q, q + m) if drive_id in REVERSALS else (m,))
        assert schedule.switches[index] == sampler.switch_rows(stack["u"][index]) == expected
        assert sampler.table_switches(drive_id, m, q) == expected
        assert schedule.starts_approaching_a_switch(index).tolist() == brute_force_starts(expected)
    with pytest.raises(ValueError):
        sampler.table_switches("T+U", 8, 120)


def shifted(stack, index, rows):
    """Return a stack in which the drive of one trajectory is stored `rows` rows late."""
    u = stack["u"].copy()
    if rows > 0:
        u[index, rows:], u[index, :rows] = stack["u"][index, :-rows], 0.0
    else:
        u[index, :rows], u[index, rows:] = stack["u"][index, -rows:], 0.0
    return dict(stack, u=u)


@pytest.mark.parametrize("drive_id", ["T+", "L", "W", "B-"])
@pytest.mark.parametrize("rows", [1, -1])
def test_a_drive_off_by_one_row_is_refused(stack, drive_id, rows):
    index = stack["drives"].index(drive_id)
    with pytest.raises(sampler.SamplerError, match="the stored drive switches at rows"):
        sampler.Sampler(shifted(stack, index, rows))


def test_a_table_off_by_one_interval_is_refused(stack):
    m = stack["m"].copy()
    m[:7] += 1
    with pytest.raises(sampler.SamplerError, match="the table gives"):
        sampler.Sampler(dict(stack, m=m))
    q = stack["q"].copy()
    q[:7] -= 1
    with pytest.raises(sampler.SamplerError, match="the table gives"):
        sampler.Sampler(dict(stack, q=q))


def test_a_reversal_that_is_not_its_tilt_through_q_is_refused(stack):
    index = stack["drives"].index("B+")
    q = int(stack["q"][index])
    y = stack["y"].copy()
    y[index, q - 3] += 1e-4  # the response differs before the drives do
    with pytest.raises(sampler.SamplerError, match="does not share the past"):
        sampler.Sampler(dict(stack, y=y))
    y = stack["y"].copy()
    y[index, q + 1] = stack["y"][partner(stack, index), q + 1]  # parted one frame late
    with pytest.raises(sampler.SamplerError, match="does not share the past"):
        sampler.Sampler(dict(stack, y=y))
    y = stack["y"].copy()  # the response one frame late throughout: row q acts on frame q + 2
    y[index, 1:], y[index, 0] = stack["y"][index, :-1], 0.0
    with pytest.raises(sampler.SamplerError, match="does not share the past"):
        sampler.Sampler(dict(stack, y=y))


def test_only_the_training_split_and_whole_families_are_sampled(stack, synth):
    for split in ("validation", "test"):
        with pytest.raises(sampler.SamplerError, match="training split only"):
            sampler.Sampler(dict(stack, split=split))
    keep = [index for index, drive_id in enumerate(stack["drives"])
            if not (drive_id == "W" and stack["family_index"][index] == 1)]
    fewer = {key: ([value[index] for index in keep] if isinstance(value, list) and len(value) == 21
                   else value[keep] if isinstance(value, np.ndarray) and len(value) == 21
                   else value) for key, value in stack.items()}
    with pytest.raises(sampler.SamplerError, match="Family TRA2 has the drives"):
        sampler.Sampler(fewer)
    short = synth.make_stack((synth.Family("TRA9", "single", ((2.5, 0.0, 1.2),), 0.03, 4, 120,
                                           "train"),))
    with pytest.raises(sampler.SamplerError, match="no start approaches a switch"):
        sampler.Sampler(short)


def test_the_sampler_keeps_none_of_the_arrays(stack, schedule):
    held = [value for value in vars(schedule).values() if isinstance(value, np.ndarray)]
    assert all(value.nbytes < 1000 for value in held)
    for value in held + schedule._starts:
        assert not np.shares_memory(value, stack["y"]) and not np.shares_memory(value, stack["u"])
        assert not any(np.shares_memory(value, stack[key]) for key in ("m", "q", "family_index"))


# ---- the half weight

def test_the_half_weight_rule():
    assert sampler.pair_weight("B+", 111, 120) == 0.5  # k + 9 = q: the last frame read is q
    assert sampler.pair_weight("B+", 112, 120) == 1.0  # reads frame q + 1 and drive row q
    assert sampler.pair_weight("B-", 0, 120) == 0.5
    for drive_id in ("Z", "T+", "T-", "L", "W"):
        assert sampler.pair_weight(drive_id, 0, 120) == 1.0
    np.testing.assert_array_equal(sampler.pair_weight("B-", np.array([110, 111, 112, 500]), 120),
                                  [0.5, 0.5, 1.0, 1.0])


def test_a_half_weight_pair_is_its_tilt_pair_over_again(stack, schedule, epoch):
    """By content: half weight exactly where the reversal's pair equals its tilt's pair."""
    trajectory_index, k, weight, _ = epoch
    assert set(np.unique(weight).tolist()) == {0.5, 1.0}
    halves = 0
    for i, start, value in zip(trajectory_index, k, weight):
        if stack["drives"][i] not in REVERSALS:
            assert value == 1.0
            continue
        mine = data.pair(stack, int(i), int(start))
        tilt = data.pair(stack, partner(stack, int(i)), int(start))
        same = all(np.array_equal(mine[key], tilt[key]) for key in mine)
        assert value == (0.5 if same else 1.0)
        assert same == (start + 9 <= stack["q"][i])
        halves += same
    assert halves == (weight == 0.5).sum() > 0
    np.testing.assert_array_equal(schedule.weights(trajectory_index, k), weight)
    # the boundary, for every reversal: k = q - 9 repeats the tilt and k = q - 8 does not
    for index, drive_id in enumerate(stack["drives"]):
        if drive_id in REVERSALS:
            q, other = int(stack["q"][index]), partner(stack, index)
            for start, expected in ((q - 9, True), (q - 8, False)):
                mine, tilt = data.pair(stack, index, start), data.pair(stack, other, start)
                assert all(np.array_equal(mine[key], tilt[key]) for key in mine) is expected
                assert schedule.weights(np.array([index]), np.array([start]))[0] == (
                    0.5 if expected else 1.0)


# ---- determinism

def test_an_epoch_is_determined_by_seed_and_number(stack, schedule, epoch):
    again = sampler.Sampler(stack).epoch(0, 42)
    for first, second in zip(epoch, again):
        np.testing.assert_array_equal(first, second)
    assert schedule.describe(epoch)["digest_sha256"] == schedule.describe(again)["digest_sha256"]


def test_another_epoch_and_another_seed_differ(schedule, epoch):
    digests = {schedule.describe(schedule.epoch(number, seed))["digest_sha256"]
               for number, seed in [(0, 42), (1, 42), (2, 42), (0, 43), (42, 0)]}
    assert len(digests) == 5
    other = schedule.epoch(1, 42)
    assert not np.array_equal(other.k, epoch.k)
    assert not np.array_equal(other.trajectory_index, epoch.trajectory_index)
    # another epoch is another draw of the same schedule
    assert schedule.describe(other)["by_group"] == schedule.describe(epoch)["by_group"]


def test_the_digest_of_a_pinned_epoch(synth):
    """A change here is a change of the code or of NumPy's stream: say which in the run record."""
    schedule = sampler.Sampler(synth.make_stack())
    description = schedule.describe(schedule.epoch(0, 42))
    assert description["digest_sha256"] == \
        "29da7635efa79360dd42b64ec90b6a79ea5c67a40eb33171435d614155f1a2e8", np.__version__


@pytest.mark.parametrize("number, seed", [(-1, 42), (0, -1)])
def test_a_negative_seed_or_epoch_is_refused(schedule, number, seed):
    with pytest.raises(ValueError):
        schedule.epoch(number, seed)


@pytest.mark.parametrize("number, seed", [(0.0, 42), (0, 42.0), (True, 42), (0, None)])
def test_a_seed_or_epoch_that_is_not_an_integer_is_refused(schedule, number, seed):
    with pytest.raises(TypeError):
        schedule.epoch(number, seed)


# ---- the description

def test_the_description_counts_the_epoch(stack, schedule, epoch):
    description = schedule.describe(epoch)
    json.dumps(description, allow_nan=False)
    trajectory_index, k, weight, group = epoch
    assert description["pairs"] == 2352 and description["families"] == 3
    assert description["trajectories"] == 21 and description["batches_of_128"] == 2352 / 128
    assert description["pairs_per_family"] == {"min": 784, "max": 784}
    assert description["by_group"] == {"rest": 72, "padded": 216, "switch": 288, "general": 1728,
                                       "undriven": 48}
    assert description["by_drive"] == {"Z": 48, **{drive: 384 for drive in data.DRIVES[1:]}}
    assert description["by_class"] == {"asymmetric": 784, "single": 784, "symmetric": 784}
    distinct = len(set(zip(trajectory_index.tolist(), k.tolist())))
    assert description["distinct_starts"] == distinct
    assert description["repeat_rate"] == pytest.approx(1 - distinct / 2352)
    assert description["eligible_starts"] == 21 * 632
    assert description["share_of_eligible_starts_drawn"] == pytest.approx(distinct / (21 * 632))
    assert description["half_weight_pairs"] == int((weight == 0.5).sum())
    assert description["half_weight_share"] == pytest.approx((weight == 0.5).mean())
    assert description["weight_sum"] == pytest.approx(weight.sum())
    by_group = description["distinct_by_group"]
    assert by_group["rest"] == {"pairs": 72, "distinct": 18, "repeat_rate": 0.75}  # 4 copies of k = 0
    assert by_group["padded"]["distinct"] <= 18 * 6
    assert sum(entry["pairs"] for entry in by_group.values()) == 2352
    assert (description["k_min"], description["k_max"]) == (int(k.min()), int(k.max()))


def test_the_digest_follows_every_array(schedule, epoch):
    digest = schedule.describe(epoch)["digest_sha256"]
    trajectory_index, k, weight, group = (values.copy() for values in epoch)
    swapped = (trajectory_index[::-1], k[::-1], weight[::-1], group[::-1])
    assert schedule.describe(swapped)["digest_sha256"] != digest  # the order is part of it
    position = int(np.nonzero(group == sampler.GENERAL)[0][0])
    regrouped = group.copy()
    regrouped[position] = sampler.SWITCH
    assert schedule.describe((trajectory_index, k, weight, regrouped))["digest_sha256"] != digest
    moved = k.copy()
    moved[position] = 631 if moved[position] != 631 else 630
    changed = (trajectory_index, moved, schedule.weights(trajectory_index, moved), group)
    assert schedule.describe(changed)["digest_sha256"] != digest


def test_the_description_refuses_what_the_schedule_cannot_give(schedule, epoch):
    trajectory_index, k, weight, group = epoch
    wrong_k = k.copy()
    wrong_k[0] = 632
    wrong_i = trajectory_index.copy()
    wrong_i[0] = 21
    for arrays in [(trajectory_index, wrong_k, weight, group), (wrong_i, k, weight, group),
                   (trajectory_index, -k - 1, weight, group),
                   (trajectory_index, k, np.ones_like(weight), group),
                   (trajectory_index, k, weight, group + 5),
                   (trajectory_index[:-1], k, weight, group),
                   (trajectory_index, k.astype(float), weight, group),
                   (trajectory_index, k, weight)]:
        with pytest.raises(ValueError):
            schedule.describe(arrays)


def test_the_report_on_the_switch_group(schedule):
    """Families with m = 8, 20 and 12: one, eight and five starts for T, L and W, 16 more for B."""
    report = schedule.switch_report()
    json.dumps(report, allow_nan=False)
    assert report["draws_per_trajectory"] == 16 and report["driven_trajectories"] == 18
    assert report["distribution"] == {"1": 4, "5": 4, "8": 4, "17": 2, "21": 2, "24": 2}
    assert report["with_fewer_eligible_starts_than_draws"] == 12
    assert report["with_one_eligible_start"] == 4 and report["fewest_eligible_starts"] == 1
    assert report["by_drive"]["T+"] == report["by_drive"]["L"] == {"1": 1, "5": 1, "8": 1}
    assert report["by_drive"]["B-"] == {"17": 1, "21": 1, "24": 1}
    assert report["by_m"] == {"8": 1, "12": 1, "20": 1}


def test_a_trajectory_with_one_eligible_start_draws_it_sixteen_times(stack, schedule, epoch):
    """The brief as written: sixteen draws with replacement, whatever the number of starts."""
    index = stack["trajectory_ids"].index("TRA1.1e.g408.L")  # m = 8
    mine = (epoch.trajectory_index == index) & (epoch.group == sampler.SWITCH)
    assert mine.sum() == 16 and set(epoch.k[mine].tolist()) == {7}
