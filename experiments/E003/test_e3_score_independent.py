"""Tests of the reviewer's independent E003 scorer and of its agreement with `e3_score`.

Owner `claude-numerics-model`. `e3_score` is imported in this file only; the module under
test never imports it. Three groups:

1. Exact cases from the definitions: an exact prediction scores 0, a frozen one 1 bitwise,
   non-finite predictions are infinite and counted, closed forms in `fractions.Fraction` on
   dyadic arrays, phase identities.
2. Agreement with `e3_score` to 1e-12 relative on synthetic predictions, and on the training
   and validation arrays of Dataset v2 with perturbed copies of the reference as predictions.
   The test split is never read: `e3_data.Source` refuses it.
3. Findings: each disagreement with `e3_score` is reproduced by a strict xfail that asserts
   the reading frozen in `review/e3_predictions.md`. Each turns into a failure (XPASS) once
   the lead's code changes, and should then be removed or rewritten.

The official-data tests find `runs/E003/data/v2-h100-001` in this checkout or, from a worktree,
in the main checkout found through `git rev-parse --git-common-dir`. They are skipped only
where neither has it (a clean clone).
"""

from __future__ import annotations

import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import e3_score as S
import e3_score_independent as si

HERE = Path(__file__).resolve().parent
THRESHOLDS = json.loads((HERE / "review" / "e3_thresholds.json").read_text(encoding="utf-8"))
RMIN = THRESHOLDS["resolved_min"]
TAIL = THRESHOLDS["tail_level"]
RTOL = 1e-12
H_AU = 0.1
DX_BOHR = 0.2
X_BOHR = (np.arange(128) - 63.5) * DX_BOHR
RUN_ID = "v2-h100-001"
INDEX = HERE / "dataset-v2" / "index.json"


def close(lead, mine) -> None:
    """Agreement to RTOL relative; inf must meet inf and NaN must meet NaN."""
    np.testing.assert_allclose(np.asarray(lead, dtype=np.float64),
                               np.asarray(mine, dtype=np.float64),
                               rtol=RTOL, atol=0.0, equal_nan=True)


# ---- synthetic references ---------------------------------------------------------------

def _gauss(centre: float, sigma: float) -> np.ndarray:
    n = np.exp(-((X_BOHR - centre) ** 2) / (2 * sigma**2))
    return n / (DX_BOHR * n.sum())


def synthetic(seed: int, n_families: int = 3) -> dict:
    """Moving Gaussian densities with link currents, drive rows by the brief's drive table.

    Not a solution of any Hamiltonian: only shapes, tails and phases matter here.
    """
    rng = np.random.default_rng(seed)
    out = {"n": [], "j": [], "u": [], "family": [], "drive": []}
    for f in range(n_families):
        A = 2 * int(rng.integers(2, 16))
        J = 2 * int(rng.integers(20, 41))
        centre, sigma = rng.uniform(-1, 1), rng.uniform(0.5, 0.8)
        tilt = X_BOHR * rng.uniform(0.02, 0.05)
        bump = 0.16 * np.exp(-((X_BOHR - centre - 0.5) ** 2) / (2 * 0.55**2))
        left = 0.16 * np.exp(-((X_BOHR - centre + 0.5) ** 2) / (2 * 0.55**2))
        for drive in ("C", "D", "L", "P", "Z"):
            u = np.zeros((100, 128))
            push = np.zeros(100)
            for k in range(100):
                if drive == "C":
                    u[k], push[k] = tilt, 1.0
                elif drive == "P" and A <= k < J:
                    u[k], push[k] = tilt, 1.0
                elif drive == "L":
                    u[k], push[k] = bump, -0.6
                elif drive == "D" and k >= A:
                    u[k], push[k] = (bump, -0.6) if k < J else (bump + left, 0.0)
            d, v = 0.0, 0.0
            n, j = np.empty((101, 128)), np.empty((101, 127))
            for k in range(101):
                n[k] = _gauss(centre + d, sigma)
                j[k] = v * 0.5 * (n[k, :-1] + n[k, 1:])
                if k < 100:
                    a = 0.3 * push[k] - 1.7 * d
                    d, v = d + H_AU * v, v + H_AU * a
            out["n"].append(n)
            out["j"].append(j)
            out["u"].append(u)
            out["family"].append(f"F{f:03d}")
            out["drive"].append(drive)
    for key in ("n", "j", "u"):
        out[key] = np.array(out[key])
    return out


def perturb(n: np.ndarray, j: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Perturbed copies with frame 0 exact, as a rollout has.

    The density gains or loses (alternately by trajectory) a number drift of 2 % by the last
    frame, so number errors sit far above round-off and have both signs; 1 % multiplicative
    noise; and additive noise of 5e-4 of each frame's peak, which makes negative density in the
    tails and at the edge of the bulk. The current gets 5 % multiplicative and 1e-4 additive
    noise, which makes infeasible links. (Both signs of the drift were added after a mutant
    without the absolute value in the lead's number error passed every test.)
    """
    rng = np.random.default_rng(seed)
    k = np.arange(n.shape[-2])[:, None] / (n.shape[-2] - 1)
    sign = np.where(np.arange(n.size // (n.shape[-1] * n.shape[-2])) % 2, -1.0, 1.0)
    sign = sign.reshape(n.shape[:-2] + (1, 1))
    peak = n.max(axis=-1, keepdims=True)
    pred_n = (n * (1 + 0.02 * sign * k + 0.01 * rng.standard_normal(n.shape))
              + 5e-4 * peak * rng.standard_normal(n.shape))
    pred_j = j * (1 + 0.05 * rng.standard_normal(j.shape)) + 1e-4 * rng.standard_normal(j.shape)
    pred_n[..., 0, :] = n[..., 0, :]
    pred_j[..., 0, :] = j[..., 0, :]
    return pred_n, pred_j


def frozen(q: np.ndarray) -> np.ndarray:
    return np.repeat(q[..., :1, :], q.shape[-2], axis=-2)


# ---- 1. exact cases ---------------------------------------------------------------------

def test_exact_prediction_scores_zero_and_frozen_scores_one_bitwise():
    ref = synthetic(1)
    for t in range(len(ref["n"])):
        exact = si.trajectory_errors(ref["n"][t], ref["j"][t], ref["n"][t], ref["j"][t], RMIN)
        held = si.trajectory_errors(frozen(ref["n"][t]), frozen(ref["j"][t]), ref["n"][t],
                                    ref["j"][t], RMIN)
        for field in si.FIELDS:
            assert exact[field]["abs_error"] == 0.0
            if ref["drive"][t] == "Z":
                assert not exact[field]["resolved"] and math.isnan(exact[field]["R"])
                assert held[field]["drift"] == 0.0
            else:
                assert exact[field]["R"] == 0.0
                assert held[field]["R"] == 1.0  # bitwise: fl(a - b) = -fl(b - a)
    scores = si.score_split(frozen(ref["n"]), frozen(ref["j"]), ref["n"], ref["j"],
                            ref["family"], ref["drive"], RMIN)
    assert scores["checkpoint"]["score"] == 1.0


def test_closed_form_separates_the_frame_range_faults():
    """Response quadratic in k, error linear in k, dyadic values: every sum is exact."""
    e_ref = np.zeros(128)
    e_ref[[10, 11, 12]] = [0.5, -0.25, 0.25]  # ||e_ref||_1 = 1 exactly
    e_err = np.zeros(128)
    e_err[[40, 90]] = [0.75, -0.25]
    k = np.arange(101, dtype=np.float64)[:, None]
    ref = 2.0**-6 * k**2 * e_ref
    pred = ref + 2.0**-8 * (k + 1) * e_err
    got = si.field_errors(pred, ref, RMIN)
    numerator = sum(Fraction(k + 1, 2**8) for k in range(1, 101))
    denominator = sum(Fraction(k * k, 2**6) for k in range(1, 101))
    assert got["numerator"] == float(numerator) and got["denominator"] == float(denominator)
    assert got["R"] == float(numerator / denominator)
    assert got["abs_error"] == float(numerator / 100)
    wrong = {
        "frame 0 included": (numerator + Fraction(1, 2**8)) / denominator,
        "frame 100 dropped": (numerator - Fraction(101, 2**8))
        / (denominator - Fraction(10**4, 2**6)),
        "frames 0..99": (numerator + Fraction(1, 2**8) - Fraction(101, 2**8))
        / (denominator - Fraction(10**4, 2**6)),
    }
    for value in wrong.values():
        assert float(value) != got["R"]
    assert len({float(v) for v in wrong.values()}) == len(wrong)
    lead = S.ratio(pred[None], ref[None], RMIN)
    assert lead["R"][0] == float(numerator / denominator)
    assert lead["absolute"][0] == float(numerator / 100)
    # drift is measured from the prediction's own frame 0, which differs from the reference's
    # here (added after a mutant measuring it from the reference frame 0 passed every test)
    drift = Fraction(100**2, 2**6) + Fraction(100, 2**8)
    assert got["drift"] == float(drift) and lead["drift"][0] == float(drift)


def test_resolution_is_inclusive_at_the_threshold():
    ref = np.zeros((101, 128))
    ref[1:, 5] = 2.0**-10  # denominator 100 * 2**-10 exactly
    pred = ref.copy()
    pred[1:, 6] = 2.0**-12
    level = 100 * 2.0**-10
    assert si.field_errors(pred, ref, level)["resolved"]
    assert not si.field_errors(pred, ref, math.nextafter(level, math.inf))["resolved"]
    assert S.ratio(pred[None], ref[None], level)["resolved"][0]


def test_nonfinite_predictions_score_infinity_in_their_field_and_stay_counted():
    ref = synthetic(2, n_families=5)
    pred_n, pred_j = perturb(ref["n"], ref["j"], 7)
    # family F000: NaN density in its C trajectory; F001: inf current in C, P, L and D
    pred_n[0, 60, 70] = np.nan
    for t in range(5, 10):
        if ref["drive"][t] != "Z":
            pred_j[t, 30, 3] = np.inf
    scores = si.score_split(pred_n, pred_j, ref["n"], ref["j"], ref["family"], ref["drive"], RMIN)
    rec = scores["records"]
    assert rec[0]["n"]["R"] == math.inf and math.isfinite(rec[0]["j"]["R"])
    assert rec[0]["n"]["abs_error"] == math.inf and rec[0]["n"]["drift"] == math.inf
    means = scores["family_means"]
    assert means["F000"]["n"] == math.inf and means["F000"]["count_n"] == 4
    assert means["F001"]["j"] == math.inf and math.isfinite(means["F001"]["n"])
    assert scores["nonfinite_trajectories"] == {"n": 1, "j": 4}
    assert scores["checkpoint"]["nonfinite_families"] == 2
    assert math.isfinite(scores["checkpoint"]["score"])  # two of five families are infinite
    # a third infinite family moves both middle values to infinity
    pred_n[10, 99, 0] = -np.inf
    again = si.score_split(pred_n, pred_j, ref["n"], ref["j"], ref["family"], ref["drive"], RMIN)
    assert again["checkpoint"]["score"] == math.inf
    lead = S.selection_score(S.trajectory_scores(pred_n, pred_j, ref["n"], ref["j"], RMIN),
                             ref["family"], ref["drive"])
    assert lead["score"] == math.inf
    # physical diagnostics of a non-finite prediction raise every flag
    diag = si.physical_diagnostics(pred_n[0], pred_j[0], ref["n"][0], ref["j"][0], DX_BOHR,
                                   H_AU, TAIL)
    assert all(si.flags(diag, THRESHOLDS).values())


def test_median_of_an_even_count_is_the_mean_of_the_middle_two():
    assert si.median([4.0, 1.0, 3.0, 2.0]) == 2.5
    assert si.median([1.0, 2.0, math.inf, math.inf]) == math.inf
    assert si.median([1.0, 2.0, 3.0, math.inf]) == 2.5
    with pytest.raises(ValueError):
        si.median([1.0, math.nan])


def test_phase_labels_by_hand_and_against_e3_score():
    u = np.zeros((5, 100, 128))
    u[1, :] = 1.0                       # C or L: onset at 0, free after
    u[2, 30:60] = 1.0                   # P: quiet to 29, onset 30, switch 60
    u[3, 30:] = 1.0
    u[3, 60:, 7] = 2.0                  # D: onset 30, switch 60
    u[4, 50, 3] = 1e-300                # a one-interval blip of one site: onset 50, switch 51
    labels = np.stack([si.phase_labels(row) for row in u])
    q, o, s, f = (si.PHASE_CODE[p] for p in si.PHASES)
    assert (labels[0] == q).all()
    assert labels[1, 0] == o and (labels[1, 1:] == f).all()
    for t in (2, 3):
        assert (labels[t, :30] == q).all() and labels[t, 30] == o and labels[t, 60] == s
        assert (labels[t, 31:60] == f).all() and (labels[t, 61:] == f).all()
    assert labels[4, 50] == o and labels[4, 51] == s and (labels[4, 52:] == f).all()
    np.testing.assert_array_equal(S.phase_labels(u), labels)
    assert list(S.PHASES) == list(si.PHASES)


def test_phase_identity_and_share():
    ref = synthetic(3)
    rng = np.random.default_rng(3)
    s_n, s_j = si.rate_scales(ref["n"], ref["j"], H_AU)
    z_n = si.rates(ref["n"], H_AU) / s_n + 0.1 * rng.standard_normal((15, 100, 128))
    z_j = si.rates(ref["j"], H_AU) / s_j + 0.1 * rng.standard_normal((15, 100, 127))
    got = si.phase_losses(z_n, z_j, ref["n"], ref["j"], ref["u"], s_n, s_j, H_AU)
    for field, width in (("n", 128), ("j", 127)):
        parts = [got["phase"][p][f"sse_{field}"] for p in si.PHASES]
        assert math.isclose(math.fsum(parts), got["sse"][field], rel_tol=1e-15)
        weighted = math.fsum(got["phase"][p]["intervals"] * width * got["phase"][p][f"loss_{field}"]
                             for p in si.PHASES)
        assert math.isclose(weighted, 1500 * width * got[f"loss_{field}"], rel_tol=1e-14)
        burst = got["phase"]["onset"][f"sse_{field}"] + got["phase"]["switch"][f"sse_{field}"]
        assert math.isclose(got[f"share_{field}"], burst / got["sse"][field], rel_tol=1e-15)
    counts = {p: got["phase"][p]["intervals"] for p in si.PHASES}
    assert counts["onset"] == 12 and counts["switch"] == 6 and sum(counts.values()) == 1500


def test_physical_exact_cases():
    n = np.tile(_gauss(0.0, 0.6), (101, 1))
    j = np.zeros((101, 127))
    base = si.physical_diagnostics(n, j, n, j, DX_BOHR, H_AU, TAIL)
    assert base["negative_mass"]["all"] == 0.0 and base["feasibility"]["all"] == 0
    assert base["number_error"] < 1e-14
    assert math.isnan(base["continuity_ratio"]["all"])  # 0 over 0: a stationary exact state
    pred_n, pred_j = n.copy(), j.copy()
    pred_n[10, 64] = -2.0**-6           # bulk site, negative mass dx * 2**-6
    pred_n[20, 0] = -2.0**-10           # tail site
    pred_j[30, 63] = math.sqrt(n[30, 63] * n[30, 64]) / DX_BOHR * 1.5   # bulk link, infeasible
    got = si.physical_diagnostics(pred_n, pred_j, n, j, DX_BOHR, H_AU, TAIL)
    assert got["negative_mass"]["bulk"] == DX_BOHR * 2.0**-6
    assert got["negative_mass"]["tail"] == DX_BOHR * 2.0**-10
    # one infeasible current, plus every link touching a negative site: n_i n_{i+1} < 0
    assert got["feasibility"]["bulk"] == 1 + 2 and got["feasibility"]["tail"] == 1
    assert got["feasibility"]["all"] == 4
    # a tie is not a violation (strict inequality), built from exactly representable values
    tie_n = np.full((101, 128), 0.25)
    tie_j = np.zeros((101, 127))
    tie_j[5, 3] = 0.25 / 0.25   # dx^2 j^2 = 0.0625 = n_i n_{i+1} with dx = 0.25
    assert 0.25**2 * tie_j[5, 3] ** 2 == 0.25 * 0.25
    tied = si.physical_diagnostics(tie_n, tie_j, tie_n, np.zeros((101, 127)), 0.25, H_AU, TAIL)
    assert tied["feasibility"]["all"] == 0
    tie_j[5, 3] = math.nextafter(1.0, 2.0)
    assert si.physical_diagnostics(tie_n, tie_j, tie_n, np.zeros((101, 127)), 0.25, H_AU,
                                   TAIL)["feasibility"]["all"] == 1
    # the same tie through e3_score (added after a mutant with >= in the lead passed every test)
    for value, expected in ((1.0, 0), (math.nextafter(1.0, 2.0), 1)):
        tie_j[5, 3] = value
        lead = S.physical(tie_n[None], tie_j[None], tie_n[None], H_AU, 0.25, TAIL)
        assert lead["feasibility_violations_bulk"][0] == expected


def test_continuity_residual_vanishes_for_a_trapezoid_flow():
    rng = np.random.default_rng(5)
    j = 1e-2 * rng.standard_normal((101, 127))
    n = np.empty((101, 128))
    n[0] = _gauss(0.0, 0.7)
    for k in range(100):
        n[k + 1] = n[k] - H_AU * si.site_divergence(0.5 * (j[k] + j[k + 1]), DX_BOHR)
    c = si.continuity_residual(n, j, H_AU, DX_BOHR)
    assert np.abs(c).max() < 1e-12
    reversed_current = si.continuity_residual(n, -j, H_AU, DX_BOHR)
    assert np.abs(reversed_current).max() > 1e-3


# ---- 2a. agreement with e3_score on synthetic predictions --------------------------------

def _compare_scores(pred_n, pred_j, ref_n, ref_j, families, drives) -> dict:
    lead = S.trajectory_scores(pred_n, pred_j, ref_n, ref_j, RMIN)
    mine = si.score_split(pred_n, pred_j, ref_n, ref_j, families, drives, RMIN)
    pairs = (("R", "R"), ("numerator", "numerator"), ("denominator", "denominator"),
             ("absolute", "abs_error"), ("drift", "drift"))
    for field in si.FIELDS:
        for lead_key, my_key in pairs:
            close(lead[field][lead_key], [r[field][my_key] for r in mine["records"]])
        np.testing.assert_array_equal(lead[field]["resolved"],
                                      [r[field]["resolved"] for r in mine["records"]])
    selection = S.selection_score(lead, families, drives)
    assert selection["families"] == list(mine["family_means"])
    close(selection["family_R_n"], [m["n"] for m in mine["family_means"].values()])
    close(selection["family_R_j"], [m["j"] for m in mine["family_means"].values()])
    close(selection["family_worse"], list(mine["checkpoint"]["worst"].values()))
    close(selection["score"], mine["checkpoint"]["score"])
    return {"lead": lead, "mine": mine, "selection": selection}


def _compare_losses(z_n, z_j, ref_n, ref_j, u, s_n, s_j):
    mine = si.phase_losses(z_n, z_j, ref_n, ref_j, u, s_n, s_j, H_AU)
    z = np.concatenate([z_n, z_j], axis=-1)
    targets = np.concatenate([si.rates(ref_n, H_AU) / s_n, si.rates(ref_j, H_AU) / s_j], axis=-1)
    lead = S.phase_losses(z, targets, S.phase_labels(u))
    for field in si.FIELDS:
        close(lead[field]["all"], mine[f"loss_{field}"])
        for p in si.PHASES:
            close(lead[field][p], mine["phase"][p][f"loss_{field}"])
        close(lead[field]["share_switch_intervals"], mine[f"share_{field}"])
    return lead, mine


def _rms_by_region(residual: np.ndarray, tail: np.ndarray) -> tuple[float, float]:
    """RMS of the continuity residual over bulk and over tail sites, from my primitives."""
    out = []
    for mask in (~tail, tail):
        values = residual[mask]
        out.append(math.sqrt(math.fsum((values**2).tolist()) / values.size) if values.size
                   else math.nan)
    return out[0], out[1]


def _compare_physical(pred_n, pred_j, ref_n, ref_j) -> dict:
    lead = S.physical(pred_n, pred_j, ref_n, H_AU, DX_BOHR, TAIL)
    lead_ref = S.physical(ref_n, ref_j, ref_n, H_AU, DX_BOHR, TAIL)
    mine = [si.physical_diagnostics(pred_n[t], pred_j[t], ref_n[t], ref_j[t], DX_BOHR, H_AU, TAIL)
            for t in range(len(ref_n))]
    close(lead["number_error"], [m["number_error"] for m in mine])
    close(lead["negative_mass_bulk"], [m["negative_mass"]["bulk"] for m in mine])
    close(lead["negative_mass_tail"], [m["negative_mass"]["tail"] for m in mine])
    np.testing.assert_array_equal(lead["feasibility_violations_bulk"],
                                  [m["feasibility"]["bulk"] for m in mine])
    np.testing.assert_array_equal(lead["feasibility_violations_tail"],
                                  [m["feasibility"]["tail"] for m in mine])
    rms_model, rms_ref = [], []
    for t in range(len(ref_n)):
        sites = si.tail_sites(ref_n[t], TAIL)
        tail = sites[:-1] | sites[1:]
        rms_model.append(_rms_by_region(si.continuity_residual(pred_n[t], pred_j[t], H_AU, DX_BOHR),
                                        tail))
        rms_ref.append(_rms_by_region(si.continuity_residual(ref_n[t], ref_j[t], H_AU, DX_BOHR),
                                      tail))
    rms_model, rms_ref = np.array(rms_model), np.array(rms_ref)
    close(lead["continuity_rms_bulk"], rms_model[:, 0])
    close(lead["continuity_rms_tail"], rms_model[:, 1])
    close(lead_ref["continuity_rms_bulk"], rms_ref[:, 0])
    close(lead_ref["continuity_rms_tail"], rms_ref[:, 1])
    return {"lead": lead, "mine": mine}


def test_agreement_on_synthetic_predictions():
    ref = synthetic(11, n_families=4)
    pred_n, pred_j = perturb(ref["n"], ref["j"], 12)
    _compare_scores(pred_n, pred_j, ref["n"], ref["j"], ref["family"], ref["drive"])
    _compare_scores(frozen(ref["n"]), frozen(ref["j"]), ref["n"], ref["j"], ref["family"],
                    ref["drive"])
    pred_n[3, 40, 2] = np.nan
    pred_j[8, 90, 100] = -np.inf
    _compare_scores(pred_n, pred_j, ref["n"], ref["j"], ref["family"], ref["drive"])
    pred_n, pred_j = perturb(ref["n"], ref["j"], 13)
    out = _compare_physical(pred_n, pred_j, ref["n"], ref["j"])
    feas = np.array([[m["feasibility"]["bulk"], m["feasibility"]["tail"]] for m in out["mine"]])
    neg = np.array([[m["negative_mass"]["bulk"], m["negative_mass"]["tail"]] for m in out["mine"]])
    assert (feas.sum(axis=0) > 0).all() and (neg.max(axis=0) > 0).all()  # not vacuous
    rng = np.random.default_rng(14)
    s_n, s_j = si.rate_scales(ref["n"], ref["j"], H_AU)
    labels = np.stack([si.phase_labels(row) for row in ref["u"]])
    burst = np.isin(labels, [si.PHASE_CODE["onset"], si.PHASE_CODE["switch"]])[..., None]
    z_n = si.rates(ref["n"], H_AU) / s_n + rng.standard_normal((20, 100, 128)) * (0.1 + burst)
    z_j = si.rates(ref["j"], H_AU) / s_j + rng.standard_normal((20, 100, 127)) * (0.1 + burst)
    _compare_losses(z_n, z_j, ref["n"], ref["j"], ref["u"], s_n, s_j)


# ---- 2b. agreement on Dataset v2, training and validation ---------------------------------

def _official_run() -> Path | None:
    roots = [HERE.parents[1]]
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                cwd=HERE, capture_output=True, text=True, check=True,
                                timeout=30).stdout.strip()
        roots.append(Path(common).parent)
    except (OSError, subprocess.SubprocessError):
        pass
    for root in roots:
        run = root / "runs" / "E003" / "data" / RUN_ID
        if (run / "record.json").is_file():
            return run
    return None


OFFICIAL_RUN = _official_run()
needs_run = pytest.mark.skipif(OFFICIAL_RUN is None, reason="Dataset v2 run not found here or "
                                                             "in the main checkout")


@pytest.fixture(scope="module")
def official() -> dict:
    import e3_data

    source = e3_data.Source(OFFICIAL_RUN, INDEX)
    stacks = {split: source.stack(split) for split in ("train", "validation")}
    with pytest.raises(e3_data.Sealed):
        source.stack("test")
    scales = json.loads((HERE / "dataset-v2" / "scales.json").read_text(encoding="utf-8"))
    return {"stacks": stacks, "scales": scales}


@needs_run
@pytest.mark.parametrize("split", ["train", "validation"])
def test_official_perturbed_predictions_agree_with_e3_score(official, split):
    st = official["stacks"][split]
    n, j, u = st["n"], st["j"], st["u"]
    pred_n, pred_j = perturb(n, j, 20261219 + (split == "validation"))
    out = _compare_scores(pred_n, pred_j, n, j, st["family"], st["drive"])
    driven = np.array([d != "Z" for d in st["drive"]])
    for field in si.FIELDS:
        assert out["lead"][field]["resolved"][driven].all()
        assert not out["lead"][field]["resolved"][~driven].any()
        r = out["lead"][field]["R"][driven]
        assert np.isfinite(r).all() and r.max() > 2 * r.min()  # a spread, not one value
    phys = _compare_physical(pred_n, pred_j, n, j)
    feas = np.array([[m["feasibility"]["bulk"], m["feasibility"]["tail"]] for m in phys["mine"]])
    neg = np.array([[m["negative_mass"]["bulk"], m["negative_mass"]["tail"]] for m in phys["mine"]])
    assert (feas.sum(axis=0) > 0).all() and (neg.max(axis=0) > 0).all()
    assert min(m["number_error"] for m in phys["mine"]) > 5e-3  # far above round-off
    s_n, s_j = official["scales"]["s_n"], official["scales"]["s_j"]
    rng = np.random.default_rng(99)
    labels = S.phase_labels(u)
    burst = np.isin(labels, [1, 2])[..., None]
    z_n = si.rates(n, H_AU) / s_n + rng.standard_normal(pred_n[:, 1:].shape) * (0.1 + burst)
    z_j = si.rates(j, H_AU) / s_j + rng.standard_normal(pred_j[:, 1:].shape) * (0.1 + burst)
    _compare_losses(z_n, z_j, n, j, u, s_n, s_j)


@needs_run
@pytest.mark.parametrize("split", ["train", "validation"])
def test_official_untrained_copy_scores_as_frozen(official, split):
    """The frozen predictions of review/e3_predictions.md, section 6, on the real arrays."""
    st = official["stacks"][split]
    n, j, u = st["n"], st["j"], st["u"]
    out = _compare_scores(frozen(n), frozen(j), n, j, st["family"], st["drive"])
    driven = np.array([d != "Z" for d in st["drive"]])
    for field in si.FIELDS:
        assert (out["lead"][field]["R"][driven] == 1.0).all()
        assert (out["lead"][field]["drift"] == 0.0).all()
    assert out["selection"]["score"] == 1.0 == out["mine"]["checkpoint"]["score"]
    s_n, s_j = official["scales"]["s_n"], official["scales"]["s_j"]
    zero_n, zero_j = np.zeros_like(n[:, 1:]), np.zeros_like(j[:, 1:])
    lead, mine = _compare_losses(zero_n, zero_j, n, j, u, s_n, s_j)
    if split == "train":
        assert abs(mine["loss_n"] - 1.0) < 1e-12 and abs(mine["loss_j"] - 1.0) < 1e-12
    counts = {p: int((S.phase_labels(u) == i).sum()) for i, p in enumerate(S.PHASES)}
    frozen_counts = THRESHOLDS["reference_predictions"][f"phase_counts_{split}"]
    assert counts == frozen_counts
    # the copy's physical diagnostics: nothing to flag (section 6)
    copy_n, copy_j = frozen(n), frozen(j)
    for t in range(len(n)):
        diag = si.physical_diagnostics(copy_n[t], copy_j[t], n[t], j[t], DX_BOHR, H_AU, TAIL)
        assert diag["negative_mass"]["all"] == 0.0 and diag["feasibility"]["all"] == 0
        assert diag["number_error"] < 1e-13
        assert diag["continuity_model"]["all"] == 0.0
        assert not any(si.flags(diag, THRESHOLDS).values())


@needs_run
def test_official_reference_guards(official):
    """Guards that need no second code: scales, onsets, continuity, resolution."""
    train = official["stacks"]["train"]
    s_n, s_j = si.rate_scales(train["n"], train["j"], H_AU)
    assert math.isclose(s_n, official["scales"]["s_n"], rel_tol=RTOL)
    assert math.isclose(s_j, official["scales"]["s_j"], rel_tol=RTOL)
    for st in official["stacks"].values():
        n, j, u, drives = st["n"], st["j"], st["u"], st["drive"]
        assert (j[:, 0] == 0.0).all()
        for t in range(len(n)):
            labels = si.phase_labels(u[t])
            for q in (n[t], j[t]):
                step = np.abs(np.diff(q, axis=0)).max(axis=1)
                moving = np.flatnonzero(step > 1e-10)   # quiet steps sit near 1e-14
                if drives[t] == "Z":
                    assert moving.size == 0
                else:
                    onset = int(np.flatnonzero(labels == si.PHASE_CODE["onset"])[0])
                    assert moving[0] == onset and step[onset] > 1e-7
            if drives[t] != "Z":
                # n and j belong together: the trapezoid residual is a small fraction of the
                # trajectory's own rate. Level 0.05 set after measuring (aligned maximum about
                # 1e-2, current of another family at least about 0.15).
                c = si.continuity_residual(n[t], j[t], H_AU, DX_BOHR)
                rate = math.sqrt(float(np.mean(si.rates(n[t], H_AU) ** 2)))
                assert math.sqrt(float(np.mean(c**2))) < 0.05 * rate


# ---- 3. findings: disagreements with e3_score, as strict xfails --------------------------

def _one_trajectory():
    ref = synthetic(21, n_families=1)
    return ref["n"][0], ref["j"][0]  # drive C


def test_my_reading_of_the_findings_cases():
    """The independent side of each finding, so that every xfail below fails on the lead only."""
    n, j = _one_trajectory()
    pred_n = n.copy()
    pred_n[50, 64] = np.nan
    assert si.physical_diagnostics(pred_n, j, n, j, DX_BOHR, H_AU, TAIL)["number_error"] == math.inf
    start = n.copy()
    start[0] = np.nan
    assert si.field_errors(start, n, RMIN)["R"] == 0.0
    shifted = n.copy()
    shifted[0] *= 1.5
    assert si.physical_diagnostics(shifted, j, n, j, DX_BOHR, H_AU, TAIL)["number_error"] < 1e-13


@pytest.mark.xfail(strict=True, reason="Finding 1: e3_score.physical returns NaN, not inf, for a "
                   "prediction holding NaN, so a level test such as number_error > 1e-2 is False "
                   "and the failed trajectory raises no physical flag")
def test_finding_1_nan_prediction_must_not_read_as_physically_clean():
    n, j = _one_trajectory()
    pred_n = n.copy()
    pred_n[50, 64] = np.nan
    out = S.physical(pred_n[None], j[None], n[None], H_AU, DX_BOHR, TAIL)
    assert out["number_error"][0] > THRESHOLDS["number_error"]
    assert out["negative_mass_bulk"][0] > THRESHOLDS["negative_mass"]


@pytest.mark.xfail(strict=True, reason="Finding 2: e3_score.selection_score raises when a family "
                   "has no resolved density but returns a score when it has no resolved current, "
                   "because Python's max(x, nan) is x and max(nan, x) is nan")
def test_finding_2_unresolved_field_is_treated_alike_in_both_fields():
    n, j = _one_trajectory()

    def outcome(n_ref, j_ref):
        scores = S.trajectory_scores(frozen(n_ref)[None], frozen(j_ref)[None], n_ref[None],
                                     j_ref[None], RMIN)
        try:
            return "score", S.selection_score(scores, ["F"], ["C"])["score"]
        except ValueError:
            return "refused", None

    no_density = outcome(frozen(n), j)     # density never moves: unresolved in n
    no_current = outcome(n, frozen(j))     # current never moves: unresolved in j
    assert no_density[0] == no_current[0]


@pytest.mark.xfail(strict=True, reason="Finding 3 (convention): e3_score.ratio scores R = inf when "
                   "only frame 0 of the prediction is non-finite; the definition sums k = 1..K, "
                   "where this prediction is exact")
def test_finding_3_frame_zero_is_not_part_of_R():
    n, _ = _one_trajectory()
    start = n.copy()
    start[0] = np.nan
    assert S.ratio(start[None], n[None], RMIN)["R"][0] == 0.0


@pytest.mark.xfail(strict=True, reason="Finding 4 (convention): e3_score.physical takes its maxima "
                   "and counts over frames 0..K, so the given frame 0 enters the number error, the "
                   "negative mass and the feasibility count of the predicted states")
def test_finding_4_physical_diagnostics_cover_predicted_frames_only():
    n, j = _one_trajectory()
    shifted = n.copy()
    shifted[0] *= 1.5
    out = S.physical(shifted[None], j[None], n[None], H_AU, DX_BOHR, TAIL)
    assert out["number_error"][0] < 1e-13
