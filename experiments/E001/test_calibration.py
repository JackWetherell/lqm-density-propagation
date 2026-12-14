"""Tests of the calibration comparison and the tilt diagnostics.

The comparison is checked on planted differences whose distance is worked out by hand, and on the
planted faults of brief.md section 3 built from the reviewer's own trajectories (densities and
scalars only, in RAM). The diagnostics are checked on trajectories of the independent route, whose
expected values follow from the equations: the lattice f-sum rule for the first step, the frames
of the pulse edges, and the work-energy relation. Hartree atomic units throughout.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import calibration as cal
import independent as ind

RED_DX = 25.8 / 33.0


@pytest.fixture(scope="module")
def red_plus() -> dict[str, np.ndarray]:
    """One-electron positive tilt on the reduced grid, with diagnostics (K = 640, G = 32)."""
    return ind.observables("1e", "red", "T+")


@pytest.fixture(scope="module")
def red_minus() -> dict[str, np.ndarray]:
    return ind.observables("1e", "red", "T-")


@pytest.fixture(scope="module")
def delayed() -> dict[str, np.ndarray]:
    """One-electron delayed pulse on intervals 5...24 of 40, nominal grid."""
    return ind.observables("1e", "k40", "D+")


def with_changes(case: dict[str, np.ndarray], **changes: np.ndarray) -> dict[str, np.ndarray]:
    copy = {key: np.array(value, copy=True) for key, value in case.items()}
    copy.update(changes)
    return copy


def shifted_late(case: dict[str, np.ndarray], frames: int = 1) -> dict[str, np.ndarray]:
    """The trajectory a solver gives when it applies every drive row `frames` intervals late.

    Exact for a start from a stationary state: frame k holds what frame k - frames should hold.
    The stored inputs x, t, v0 and u are left as intended.
    """
    out = with_changes(case)
    for key in ("n", "j_link", "norm2", "X", "X2", "N_left", "E_kin", "E_int", "P_same"):
        if key in case:
            out[key] = np.concatenate([np.repeat(case[key][:1], frames, axis=0),
                                       case[key][:-frames]])
    return out


# ---------------------------------------------------------------------------------------------
# density_distance and compare_case
# ---------------------------------------------------------------------------------------------


def test_density_distance_by_hand():
    a = np.array([0.5, 0.5, 0.0])
    b = np.array([0.0, 0.5, 0.5])
    # dx * (0.5 + 0 + 0.5) / (2 N)
    assert cal.density_distance(a, b, 0.2, 1) == pytest.approx(0.1, rel=1e-15)
    assert cal.density_distance(a, b, 0.2, 2) == pytest.approx(0.05, rel=1e-15)
    stacked = cal.density_distance(np.stack([a, b, a]), b, 0.2, 1)
    assert stacked.shape == (3,)
    assert np.allclose(stacked, [0.1, 0.0, 0.1], rtol=1e-15)
    assert cal.density_distance(a, a, 0.2, 1) == 0.0


def test_identical_case_passes_and_is_json_serialisable(red_plus):
    result = cal.compare_case(with_changes(red_plus), red_plus, "1e")
    assert result["inputs_match"] and result["input_mismatches"] == []
    assert result["density_comparable"] and result["within_limit"]
    assert result["max_d"] == 0.0
    assert result["first_frame_above_limit"] is None
    assert len(result["d"]) == 641 and result["n_frames"] == 641
    assert result["limit"] == 1e-6
    assert result["dx_bohr"] == pytest.approx(RED_DX, rel=1e-14)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_planted_density_difference_is_found_at_its_frame(red_plus):
    # Move delta from point 10 to point 20 in frame 7: D = dx * 2 delta / (2 N) = dx * delta.
    for delta, flagged in ((2e-6, True), (1e-6, False)):  # D = 1.56e-6 and 7.8e-7
        n = red_plus["n"].copy()
        n[7, 10] -= delta
        n[7, 20] += delta
        result = cal.compare_case(with_changes(red_plus, n=n), red_plus, "1e")
        assert result["inputs_match"]
        assert result["max_d"] == pytest.approx(RED_DX * delta, rel=1e-6)
        assert result["argmax_frame"] == 7
        assert result["first_frame_above_limit"] == (7 if flagged else None)
        assert result["within_limit"] is (not flagged)
        assert result["n_frames_above_limit"] == (1 if flagged else 0)
    # For two electrons the same change is half as far.
    result = cal.compare_case(with_changes(red_plus, n=n), red_plus, "2e")
    assert result["max_d"] == pytest.approx(RED_DX * 1e-6 / 2, rel=1e-6)


def test_planted_input_mismatches_are_found(red_plus):
    one_row_late = np.roll(red_plus["u"], 1, axis=0)  # rows 1...20 driven instead of 0...19
    result = cal.compare_case(with_changes(red_plus, u=one_row_late), red_plus, "1e")
    assert not result["inputs_match"]
    assert [m["key"] for m in result["input_mismatches"]] == ["u"]
    worst = result["input_mismatches"][0]
    assert worst["problem"] == "values"
    assert worst["max_abs_difference"] == pytest.approx(0.05 * 15.5 * RED_DX, rel=1e-12)
    assert worst["index_of_max"][0] in (0, 20)
    assert result["within_limit"]  # the density itself is untouched, and both facts are reported

    flipped = cal.compare_case(with_changes(red_plus, u=-red_plus["u"]), red_plus, "1e")
    assert [m["key"] for m in flipped["input_mismatches"]] == ["u"]

    offset = cal.compare_case(with_changes(red_plus, v0=red_plus["v0"] + 1e-9), red_plus, "1e")
    assert [m["key"] for m in offset["input_mismatches"]] == ["v0"]
    harmless = cal.compare_case(with_changes(red_plus, v0=red_plus["v0"] + 1e-13), red_plus, "1e")
    assert harmless["inputs_match"]

    stretched = cal.compare_case(with_changes(red_plus, t=red_plus["t"] * 1.001), red_plus, "1e")
    assert [m["key"] for m in stretched["input_mismatches"]] == ["t"]

    other_grid = with_changes(red_plus, x=red_plus["x"][:-1])
    result = cal.compare_case(other_grid, red_plus, "1e")
    assert result["input_mismatches"][0] == {"key": "x", "problem": "shape",
                                             "candidate_shape": [31], "reference_shape": [32]}
    missing = {key: value for key, value in red_plus.items() if key != "v0"}
    result = cal.compare_case(missing, red_plus, "1e")
    assert result["input_mismatches"][0]["problem"] == "missing from candidate"


def test_density_that_cannot_be_compared_is_never_a_pass(red_plus):
    short = cal.compare_case(with_changes(red_plus, n=red_plus["n"][:-1]), red_plus, "1e")
    assert not short["density_comparable"] and not short["within_limit"]
    assert short["d"] == [] and short["max_d"] is None

    n = red_plus["n"].copy()
    n[3, 4] = np.nan
    broken = cal.compare_case(with_changes(red_plus, n=n), red_plus, "1e")
    assert not broken["within_limit"]
    assert broken["first_frame_above_limit"] == 3
    assert broken["d"][3] is None and broken["n_nonfinite_frames"] == 1
    json.dumps(broken, allow_nan=False)

    complex_n = cal.compare_case(with_changes(red_plus, n=red_plus["n"] + 0j), red_plus, "1e")
    assert not complex_n["density_comparable"] and not complex_n["within_limit"]
    with pytest.raises(ValueError):
        cal.compare_case(red_plus, red_plus, "3e")


def test_the_planted_faults_of_the_brief_are_rejected(red_plus, red_minus):
    reference = red_plus

    # Swapped signs: the -F trajectory stored under the +F inputs.
    swapped = cal.compare_case(with_changes(red_plus, n=red_minus["n"]), reference, "1e")
    assert swapped["inputs_match"] and not swapped["within_limit"]
    assert swapped["first_frame_above_limit"] == 1

    # Frozen driven density.
    frozen_n = np.repeat(red_plus["n"][:1], 641, axis=0)
    frozen = cal.compare_case(with_changes(red_plus, n=frozen_n), reference, "1e")
    assert frozen["first_frame_above_limit"] == 1 and frozen["d"][0] == 0.0
    # The mirror pair differs twice as much as the frozen density at first order in the tilt.
    assert swapped["d"][1] == pytest.approx(2 * frozen["d"][1], rel=1e-3)

    # One-interval shift, late: every frame holds the previous one.
    late = cal.compare_case(shifted_late(red_plus), reference, "1e")
    assert late["first_frame_above_limit"] == 1
    assert late["d"][1] == pytest.approx(frozen["d"][1], rel=1e-12)
    assert late["max_d"] < frozen["max_d"]

    # One percent norm loss from frame 100 on: D = 0.01 / 2 exactly, at every such frame.
    lossy_n = red_plus["n"].copy()
    lossy_n[100:] *= 0.99
    lossy = cal.compare_case(with_changes(red_plus, n=lossy_n), reference, "1e")
    assert lossy["first_frame_above_limit"] == 100
    assert np.allclose(lossy["d"][100:], 0.005, rtol=1e-9)
    assert lossy["n_frames_above_limit"] == 541


# ---------------------------------------------------------------------------------------------
# tilt_diagnostics
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_tilt_diagnostics_on_an_exact_trajectory(sector):
    n_el = cal.N_ELECTRONS[sector]
    case = ind.observables(sector, "red", "T+")
    result = cal.tilt_diagnostics(case, sector, slope_ha_per_bohr=0.05, first_active=0,
                                  last_active=19)
    json.dumps(result, allow_nan=False)
    moment = result["first_moment"]
    # Mass term N - dx**2 E_kin: below the continuum value N by the lattice term, here several
    # percent because dx**2 = 0.611.
    assert moment["mass_term_at_switch_on"] == pytest.approx(
        n_el - RED_DX**2 * case["E_kin"][0], rel=1e-12)
    assert 0.80 * n_el < moment["mass_term_at_switch_on"] < 0.99 * n_el
    # First driven step: -F M dt**2 / 2, with a relative correction Omega2 dt**2 / 12 < 1e-3.
    step = moment["first_step"]
    assert step["frame"] == 1
    assert step["predicted_leading_bohr"] == pytest.approx(
        -0.05 * moment["mass_term_at_switch_on"] * 0.05**2 / 2, rel=1e-12)
    assert step["measured_over_leading"] == pytest.approx(1.0, abs=1e-3)
    assert abs(step["expected_relative_correction"]) < 1e-3
    assert moment["second_step"]["measured_over_leading"] == pytest.approx(1.0, abs=2e-3)
    assert moment["sign_opposite_to_slope"] and moment["expected_sign"] == -1.0
    assert moment["n_active_frames_checked"] == 20

    switch = result["switch"]
    assert (switch["departure_frame_measured"], switch["departure_frame_predicted"]) == (1, 1)
    assert (switch["on_frame_measured"], switch["on_frame_predicted"]) == (0, 0)
    assert (switch["off_frame_measured"], switch["off_frame_predicted"]) == (20, 20)
    assert switch["edges_at_predicted_frames"] and switch["edges_within_one_frame"]
    assert switch["jump_on_measured"] == pytest.approx(switch["jump_on_predicted"], rel=0.05)
    assert switch["jump_off_measured"] == pytest.approx(switch["jump_off_predicted"], rel=0.05)
    assert switch["largest_background_jump"] < 0.1 * abs(switch["jump_off_predicted"])

    segments = result["work_energy"]
    assert [(s["first_frame"], s["last_frame"], s["slope_ha_per_bohr"]) for s in segments] == [
        (0, 20, 0.05), (20, 640, 0.0)]
    for segment in segments:
        assert segment["max_abs_residual_ha"] < 1e-10
    assert segments[0]["energy_change_measured_ha"] > 0.0  # the pulse does positive work
    assert segments[0]["energy_change_measured_ha"] == pytest.approx(
        -0.05 * (case["X"][20] - case["X"][0]), rel=1e-7)

    mapping = result["array_mapping"]
    assert (mapping["first_tilted_interval_measured"],
            mapping["last_tilted_interval_measured"],
            mapping["n_tilted_intervals_measured"]) == (0, 19, 20)
    assert mapping["max_abs_slope_error_on_active_ha_per_bohr"] < 1e-14
    assert mapping["max_abs_slope_on_inactive_ha_per_bohr"] == 0.0
    assert mapping["max_abs_departure_from_linear_ha"] < 1e-14
    assert result["consistency"]["max_abs_stored_X_minus_dx_sum_x_n_bohr"] < 1e-13
    assert result["consistency"]["max_abs_norm2_times_N_minus_dx_sum_n"] < 1e-12


def test_tilt_diagnostics_on_the_delayed_pulse(delayed):
    result = cal.tilt_diagnostics(delayed, "1e", slope_ha_per_bohr=0.05, first_active=5,
                                  last_active=24)
    switch = result["switch"]
    assert switch["departure_frame_measured"] == 6  # interval 5 is first felt at frame 6
    assert switch["on_frame_measured"] == 5 and switch["off_frame_measured"] == 25
    assert switch["edges_at_predicted_frames"]
    assert switch["max_abs_moment_change_before_switch_on_bohr"] < 1e-12
    assert result["first_moment"]["first_step"]["frame"] == 6
    assert result["first_moment"]["first_step"]["measured_over_leading"] == pytest.approx(
        1.0, abs=2e-4)  # nominal grid: Omega2 dt**2 / 12 is below 1e-4
    assert result["first_moment"]["sign_opposite_to_slope"]
    assert [(s["first_frame"], s["last_frame"]) for s in result["work_energy"]] == [
        (0, 5), (5, 25), (25, 40)]
    assert max(s["max_abs_residual_ha"] for s in result["work_energy"]) < 1e-11
    assert result["work_energy"][0]["energy_change_measured_ha"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("direction", ["late", "early"])
def test_a_one_interval_shift_moves_every_edge_by_one_frame(delayed, direction):
    if direction == "late":
        shifted = shifted_late(delayed)
        expected_error = +1
    else:  # every frame holds the next one; the last frame is dropped with its inputs
        shifted = {key: value[1:] if key not in ("x", "v0", "t", "u") else value
                   for key, value in delayed.items()}
        shifted["t"] = delayed["t"][:-1]
        shifted["u"] = delayed["u"][:-1]
        expected_error = -1
    result = cal.tilt_diagnostics(shifted, "1e", slope_ha_per_bohr=0.05, first_active=5,
                                  last_active=24)
    switch = result["switch"]
    assert switch["frame_error_departure"] == expected_error
    assert switch["frame_error_on"] == expected_error
    assert switch["frame_error_off"] == expected_error
    assert not switch["edges_at_predicted_frames"]
    assert switch["edges_within_one_frame"]  # the loose reading cannot reject this fault
    # The work-energy relation on the intended segments breaks by about F**2 M dt * tau.
    worst = max(s["max_abs_residual_ha"] for s in result["work_energy"])
    assert worst > 1e-6
    # The stored drive is still the intended one, so the array mapping alone sees nothing.
    assert result["array_mapping"]["first_tilted_interval_measured"] == 5


def test_swapped_sign_and_frozen_trajectories_show_in_the_first_moment(red_plus, red_minus):
    swapped = cal.tilt_diagnostics(with_changes(red_minus, u=red_plus["u"]), "1e",
                                   slope_ha_per_bohr=0.05, first_active=0, last_active=19)
    assert not swapped["first_moment"]["sign_opposite_to_slope"]
    assert swapped["first_moment"]["first_frame_with_wrong_sign"] == 1
    assert swapped["first_moment"]["first_step"]["measured_over_leading"] == pytest.approx(
        -1.0, abs=1e-3)

    frozen = with_changes(red_plus)
    for key in ("n", "X", "E_kin", "E_int", "norm2"):
        frozen[key] = np.repeat(red_plus[key][:1], 641, axis=0)
    result = cal.tilt_diagnostics(frozen, "1e", slope_ha_per_bohr=0.05, first_active=0,
                                  last_active=19)
    assert result["switch"]["departure_frame_measured"] is None
    assert not result["switch"]["edges_at_predicted_frames"]
    assert not result["switch"]["edges_within_one_frame"]
    assert not result["first_moment"]["sign_opposite_to_slope"]
    assert result["first_moment"]["first_step"]["measured_over_leading"] == 0.0


def test_a_hidden_norm_loss_shows_in_the_consistency_values(red_plus):
    # Density renormalised to N while the state has lost one percent of its norm.
    hidden = with_changes(red_plus, norm2=red_plus["norm2"] * 0.99)
    result = cal.tilt_diagnostics(hidden, "1e", slope_ha_per_bohr=0.05, first_active=0,
                                  last_active=19)
    assert result["consistency"]["max_abs_norm2_times_N_minus_dx_sum_n"] == pytest.approx(
        0.01, rel=1e-6)


def test_tilt_diagnostics_rejects_impossible_arguments(red_plus):
    with pytest.raises(ValueError):
        cal.tilt_diagnostics(red_plus, "1e", slope_ha_per_bohr=0.0, first_active=0,
                             last_active=19)
    with pytest.raises(ValueError):
        cal.tilt_diagnostics(red_plus, "1e", slope_ha_per_bohr=0.05, first_active=5,
                             last_active=640)
