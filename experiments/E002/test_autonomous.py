"""Tests of the autonomous rollout and the selection score of E002b (brief section 5)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import autonomous as A
from model import Config, Model

SCALES = {"y_rms": 0.02, "u_rms": 0.05, "v0_rms": 0.9}


def make(seed: int = 0) -> Model:
    torch.manual_seed(seed)
    config = Config()
    x = (torch.arange(config.n_points) - (config.n_points - 1) / 2) * config.dx_bohr
    return Model(config, SCALES, x).double()


class Frozen(torch.nn.Module):
    def response(self, y_hist, u_hist, v0, u_future):
        return torch.zeros(y_hist.shape[0], 8, 128, dtype=y_hist.dtype)


class Recorder(torch.nn.Module):
    """Records what each call was given and answers with a recognisable forecast."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = []

    def response(self, y_hist, u_hist, v0, u_future):
        self.calls.append((y_hist.clone(), u_hist.clone(), u_future.clone()))
        k = len(self.calls) - 1
        steps = torch.arange(1, 9, dtype=y_hist.dtype)
        return ((k + steps)[None, :, None] * torch.ones(y_hist.shape[0], 8, 128, dtype=y_hist.dtype))


def test_a_rollout_feeds_back_only_its_first_forecast_and_the_prescribed_drive():
    rows = 20
    u = torch.arange(1, rows + 1, dtype=torch.float64)[None, :, None] * torch.ones(2, rows, 128, dtype=torch.float64)
    v0 = torch.zeros(2, 128, dtype=torch.float64)
    recorder = Recorder()
    y, disagreement = A.rollout(recorder, u, v0)
    assert y.shape == (2, rows + 1, 128) and len(recorder.calls) == rows
    assert torch.count_nonzero(y[:, 0]) == 0
    assert torch.equal(y[0, 1:, 0], torch.arange(1, rows + 1, dtype=torch.float64))   # frame k+1 = k+1
    y_hist, u_hist, u_future = recorder.calls[0]
    assert torch.count_nonzero(y_hist) == 0                        # from rest
    assert torch.count_nonzero(u_hist[:, :7]) == 0 and bool((u_hist[:, 7] == 1).all())   # row 0 only
    assert u_future[0, :, 0].tolist() == [2, 3, 4, 5, 6, 7, 8]                           # rows 1 ... 7
    y_hist, u_hist, u_future = recorder.calls[10]
    assert y_hist[0, :, 0].tolist() == [3, 4, 5, 6, 7, 8, 9, 10]   # its own forecasts of frames 3 ... 10
    assert u_hist[0, :, 0].tolist() == [4, 5, 6, 7, 8, 9, 10, 11]  # rows 3 ... 10
    assert u_future[0, :, 0].tolist() == [12, 13, 14, 15, 16, 17, 18]
    _, _, u_future = recorder.calls[rows - 1]
    assert torch.count_nonzero(u_future) == 0                      # no row exists after the last
    # The recorder's forecasts of a frame agree between calls, so the disagreement is zero.
    assert torch.isnan(disagreement[:, 0]).all() and torch.count_nonzero(disagreement[:, 1:]) == 0


def test_the_disagreement_is_the_mean_d_between_overlapping_forecasts():
    class Drifting(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = -1

        def response(self, y_hist, u_hist, v0, u_future):
            self.k += 1          # every forecast of this call is the constant k
            return torch.full((y_hist.shape[0], 8, 128), float(self.k), dtype=y_hist.dtype)

    rows = 12
    _, disagreement = A.rollout(Drifting(), torch.zeros(1, rows, 128, dtype=torch.float64),
                                torch.zeros(1, 128, dtype=torch.float64))
    # Successive calls differ by one at every point: D = (0.2 / 2) * 128 * 1.
    assert torch.allclose(disagreement[0, 1:], torch.full((rows - 1,), 12.8, dtype=torch.float64))


def test_the_rollout_of_the_real_model_matches_calling_it_step_by_step():
    model = make()
    generator = torch.Generator().manual_seed(3)
    u = 0.05 * torch.randn(2, 12, 128, generator=generator, dtype=torch.float64)
    v0 = -torch.rand(2, 128, generator=generator, dtype=torch.float64)
    y, _ = A.rollout(model, u, v0)
    y_hist = torch.zeros(2, 8, 128, dtype=torch.float64)
    padded = torch.cat([torch.zeros(2, 7, 128, dtype=torch.float64), u,
                        torch.zeros(2, 8, 128, dtype=torch.float64)], dim=1)
    with torch.no_grad():
        for k in range(12):
            out = model.response(y_hist, padded[:, k:k + 8], v0, padded[:, k + 8:k + 15])
            assert torch.allclose(y[:, k + 1], out[:, 0], atol=1e-14, rtol=0)
            y_hist = torch.cat([y_hist[:, 1:], out[:, :1]], dim=1)
    assert model.training                                   # the mode is put back


def toy(n_families: int = 4, frames: int = 641, seed: int = 5):
    generator = np.random.default_rng(seed)
    families, driven = [], []
    for index in range(n_families):
        for drive in ("Z", "T+", "L"):
            families.append(f"F{index}")
            driven.append(drive != "Z")
    solver = 0.02 * generator.standard_normal((len(families), frames, 128))
    solver[:, 0] = 0.0
    solver[~np.array(driven)] = 0.0
    return solver, families, driven


def test_a_frozen_prediction_scores_one_and_a_perfect_one_zero():
    solver, families, driven = toy()
    frozen = A.score(np.zeros_like(solver), solver, families, driven, floor=1e-12)
    assert frozen["valid"] and frozen["score"] == pytest.approx(1.0, abs=1e-14)
    assert frozen["medians"] == pytest.approx([1.0] * 5)
    assert np.nanmax(np.abs(frozen["R"][np.array(driven)] - 1.0)) < 1e-14
    assert np.isnan(frozen["R"][~np.array(driven)]).all()         # Z is not scored by R
    assert frozen["counts"]["undriven"] == 4 and frozen["counts"]["resolved_by_horizon"] == [8] * 5
    perfect = A.score(solver.copy(), solver, families, driven, floor=1e-12)
    assert perfect["score"] == 0.0


def test_the_horizons_average_frames_one_to_the_endpoint():
    solver, families, driven = toy()
    predicted = solver.copy()
    predicted[:, 20] += 1.0          # the endpoint of the first horizon
    predicted[:, 0] += 5.0           # frame 0 is never scored
    result = A.score(predicted, solver, families, driven, floor=1e-12)
    assert result["last_frames"] == [20, 80, 160, 320, 640]
    d = 0.5 * 0.2 * 128 * 1.0
    assert result["E"][1] == pytest.approx([d / 20, d / 80, d / 160, d / 320, d / 640])
    predicted = solver.copy()
    predicted[:, 21] += 1.0          # one frame past it
    assert A.score(predicted, solver, families, driven, floor=1e-12)["E"][1, 0] == 0.0


def test_the_score_is_the_mean_of_medians_over_families_of_means_over_drives():
    solver, families, driven = toy(n_families=3)
    predicted = solver.copy()
    scale = {"F0": 0.0, "F1": 0.5, "F2": 4.0}
    for row, family in enumerate(families):
        if driven[row]:
            # Errors of size c * response on one drive and none on the other: family mean c / 2.
            predicted[row] = solver[row] * (1 + (scale[family] if row % 3 == 1 else 0.0))
    result = A.score(predicted, solver, families, driven, floor=1e-12)
    assert result["family_means"][:, 0] == pytest.approx([0.0, 0.25, 2.0])
    assert result["medians"] == pytest.approx([0.25] * 5)          # the median, not the mean 0.75
    assert result["score"] == pytest.approx(0.25)


def test_unresolved_cases_and_missing_families_are_counted_and_never_dropped_silently():
    solver, families, driven = toy()
    solver[1] *= 1e-12               # F0's T+ now responds below ten floors
    solver[2] *= 1e-12               # and its L too: F0 has no resolved drive
    result = A.score(np.zeros_like(solver), solver, families, driven, floor=1e-9)
    assert result["counts"]["unresolved_driven_by_horizon"] == [2] * 5
    assert result["families_without_a_resolved_drive"]["1"] == ["F0"]
    assert result["valid"] and result["score"] == pytest.approx(1.0)   # the median of the other three


def test_a_rollout_that_is_not_finite_invalidates_the_checkpoint():
    solver, families, driven = toy()
    predicted = solver.copy()
    predicted[5, 400, 7] = np.nan
    result = A.score(predicted, solver, families, driven, floor=1e-12)
    assert not result["valid"] and result["score"] is None and not result["finite"]
    predicted[5, 400, 7] = np.inf
    assert A.score(predicted, solver, families, driven, floor=1e-12)["score"] is None


def test_bad_inputs_are_refused():
    solver, families, driven = toy(frames=100)
    with pytest.raises(ValueError, match="longest horizon"):
        A.score(solver, solver, families, driven, floor=1e-12)
    with pytest.raises(ValueError, match="whole number of steps"):
        A.last_frames(0.05, (1.03,))


def test_diagnostics_measure_without_clipping_or_renormalising():
    x = (np.arange(128) - 63.5) * 0.2
    n0 = np.tile(np.exp(-x**2) / np.sqrt(np.pi), (2, 1))
    solver = np.zeros((2, 5, 128))
    predicted = np.zeros((2, 5, 128))
    predicted[1, 3, 0] = -0.5                     # a negative density in one frame
    found = A.diagnostics(predicted, solver, n0, x)
    assert found["min_density"][0] > 0 and found["min_density"][1] == pytest.approx(n0[1, 0] - 0.5)
    assert found["negative_mass"][0] == 0.0 and found["negative_mass"][1] < 0
    assert found["population_error"][1] == pytest.approx(0.2 * 0.5)
    assert found["population_error"][0] == 0.0 and found["final_error"][1] == 0.0
