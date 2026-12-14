"""Tests of the planted faults of section 3: each is caught, by the check meant to catch it."""

import numpy as np
import pytest

import check
import faults
import schema
import writer


def by_name(outcome, sector):
    return {fault["fault"]: fault for fault in outcome["faults"] if fault["sector"] == sector}


def test_shifted_moves_rows_and_fills_with_zero():
    u = np.arange(12.0).reshape(4, 3) + 1
    late = faults.shifted(u, 1)
    assert not late[0].any() and np.array_equal(late[1:], u[:-1])
    early = faults.shifted(u, -1)
    assert not early[-1].any() and np.array_equal(early[:-1], u[1:])
    assert np.array_equal(faults.shifted(u, 0), u)
    assert not np.shares_memory(faults.shifted(u, 0), u)


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_each_fault_is_caught_by_the_check_built_for_it(tiny_runs, sector):
    found = by_name(tiny_runs["calibration_outcome"], sector)
    assert set(found) == {"swapped_signs", "frozen_density", "shift_late_nominal",
                          "shift_early_diagnostic", "shift_late_diagnostic", "norm_loss",
                          "state_field_at_writer"}
    assert all(fault["caught"] and not fault["serialised"] for fault in found.values())
    assert "independent.reference" in found["swapped_signs"]["failed_checks"]
    assert found["frozen_density"]["failed_checks"] == ["independent.reference"]
    for name in ("shift_late_nominal", "shift_early_diagnostic", "shift_late_diagnostic"):
        # A one-interval shift is seen against the independent route and, with no reference
        # at all, in the frame at which the first moment starts to move.
        assert {"independent.reference", "timing.switch_departure"} <= set(found[name]["failed_checks"])
        # The stored drive is the correct one, so the row checks cannot see this fault.
        assert "timing.first_active" not in found[name]["failed_checks"]
    assert {"output.norm", "output.number"} <= set(found["norm_loss"]["failed_checks"])
    assert found["norm_loss"]["worst_values"]["output.norm"] == pytest.approx(0.01, rel=1e-6)
    assert found["state_field_at_writer"]["failed_checks"] == ["writer.check_payload"]
    assert found["state_field_at_writer"]["worst_values"] == {"fields_rejected": 2, "files_created": 0}


def test_a_checker_with_no_checks_catches_nothing(tiny_runs, tiny_tables):
    run = check.load_run(tiny_runs["calibration_dir"])
    import independent

    keys = [(sector, variant, drive) for sector in schema.N_ELECTRONS
            for variant, drive in (("nom", "T+"), ("nom", "T-"), ("k40", "D+"))]
    stored = {key: run.trajectory(check.tid("CAL", *key)) for key in keys}
    references = {key: independent.observables(*key) for key in keys}
    results = faults.planted_faults(stored, references, lambda *args: [])
    density_faults = [f for f in results if f["fault"] != "state_field_at_writer"]
    assert len(density_faults) == 12 and not any(f["caught"] for f in density_faults)


def test_faults_without_their_ingredients_are_reported_as_not_caught():
    results = faults.planted_faults({}, {}, lambda *args: [])
    missing = [f for f in results if f["fault"] != "state_field_at_writer"]
    assert len(missing) == 12 and not any(f["caught"] for f in missing)
    assert all("lacks a trajectory" in f["reason"] for f in missing)
    # The writer fault needs no run, so it is still exercised.
    assert all(f["caught"] for f in results if f["fault"] == "state_field_at_writer")


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_a_writer_that_checks_nothing_fails_the_state_field_fault(sector, monkeypatch):
    # With its gate removed the writer would store the stand-in arrays. The fault must say so.
    monkeypatch.setattr(writer, "check_payload", lambda payload: None)
    result = faults.state_field_fault(sector)
    assert not result["caught"] and result["failed_checks"] == []
    assert result["serialised"] and result["worst_values"]["fields_rejected"] == 0
