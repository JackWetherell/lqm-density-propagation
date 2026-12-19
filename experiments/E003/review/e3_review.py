"""Reviewer's recomputation of the E003 evaluation `e003-001` (claude-numerics-model).

Three phases, run in this order so that the reviewer's numbers exist before the evaluation's are
read:

    mine      From the saved autonomous rollout states and the validation reference, with
              `e3_score_independent` only: per-trajectory R, family means, checkpoint score per
              seed, pooled medians, an own stratified bootstrap and the frozen verdict rule,
              physical flags at the frozen levels (both continuity aggregates), tail shares, epoch 0
              of every run's history, and the reference branch sizes built from the dataset.
    branches  The field-change and stability numbers of chosen seeds, recomputed on the CPU with an
              own propagation loop that shares only the network's forward call with the
              evaluation, and a partial autonomous rollout as a check of the saved states.
    compare   Reads the evaluation's arrays and `metrics.json` and reports every disagreement.

Usage, from this worktree or the main checkout (paths are found from `--main`):

    OPENBLAS_NUM_THREADS=1 <main>/.venv/bin/python experiments/E003/review/e3_review.py \
        --main <main> --out <scratch>/review-out --phase mine
    ... --phase branches --seeds 42 44
    ... --phase compare

Hartree atomic units. The test split is never read: `e3_data.Source` refuses it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E3 = HERE.parent
sys.path.insert(0, str(E3))

import e3_score_independent as si  # noqa: E402

THRESHOLDS = json.loads((HERE / "e3_thresholds.json").read_text(encoding="utf-8"))
RMIN, TAIL = THRESHOLDS["resolved_min"], THRESHOLDS["tail_level"]
H_AU, DX_BOHR = 0.1, 0.2
SEEDS = (42, 43, 44, 45, 46)
STEPS = (1, 4, 8)
EVAL_ID = "e003-001"
CLASSES = ("single", "symmetric", "asymmetric")


def write(path: Path, obj) -> str:
    """Sorted JSON with non-finite floats as strings; returns its SHA-256."""
    def plain(v):
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, np.ndarray):
            return plain(v.tolist())
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            v = float(v)
            return v if math.isfinite(v) else ("nan" if math.isnan(v) else ("inf" if v > 0 else "-inf"))
        return v
    text = json.dumps(plain(obj), indent=1, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def validation_stack(main: Path) -> dict:
    import e3_data
    source = e3_data.Source(main / "runs" / "E003" / "data" / "v2-h100-001", E3 / "dataset-v2" / "index.json")
    return source.stack("validation")


def states(main: Path, seed: int) -> dict:
    path = main / "runs" / "E003" / "eval" / EVAL_ID / f"e003-lr1e-3-s{seed}.best.states.npz"
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


# ---- an own bootstrap, independent of e3_score.bootstrap

def my_bootstrap(values: np.ndarray, strata: np.ndarray | None, resamples: int = 10_000,
                 seed: int = 1729, level: float = 0.95) -> dict:
    """Percentile interval of the median over families, resampled within strata (or not at all).

    Infinite values are kept; the ends are order statistics (inverted CDF), so infinity reaching
    an end gives infinity and never NaN.
    """
    rng = np.random.default_rng(seed)
    values = np.asarray(values, np.float64)
    groups = [np.arange(values.size)] if strata is None else \
        [np.flatnonzero(strata == c) for c in sorted(set(strata.tolist()))]
    draws = np.empty(resamples)
    for b in range(resamples):
        picked = np.concatenate([g[rng.integers(0, g.size, size=g.size)] for g in groups])
        draws[b] = np.median(values[picked])
    tail = (1 - level) / 2
    lo, hi = (float(np.quantile(draws, p, method="inverted_cdf")) for p in (tail, 1 - tail))
    return {"median": float(np.median(values)), "low": lo, "high": hi}


def frozen_verdict(n: dict, j: dict) -> bool:
    return n["median"] < 1 and n["high"] < 1 and j["median"] < 1 and j["high"] < 1


# ---- phase 1: mine

def rms_by_region(residual: np.ndarray, tail: np.ndarray) -> tuple[float, float]:
    out = []
    for mask in (~tail, tail):
        v = residual[mask]
        out.append(math.sqrt(math.fsum((v * v).tolist()) / v.size) if v.size else math.nan)
    return out[0], out[1]


def physical_flags(n_hat, j_hat, n_ref, j_ref) -> dict:
    """Frozen flags of one trajectory; continuity by my L1 aggregate and by the RMS one."""
    d = si.physical_diagnostics(n_hat, j_hat, n_ref, j_ref, DX_BOHR, H_AU, TAIL)
    out = {"number_error": d["number_error"],
           **{f"negative_mass_{r}": d["negative_mass"][r] for r in ("bulk", "tail")},
           **{f"feasibility_{r}": d["feasibility"][r] for r in ("bulk", "tail")},
           **{f"continuity_l1_ratio_{r}": d["continuity_ratio"][r] for r in ("bulk", "tail")}}
    sites = si.tail_sites(n_ref, TAIL)
    tail = sites[:-1] | sites[1:]
    model = rms_by_region(si.continuity_residual(n_hat, j_hat, H_AU, DX_BOHR), tail)
    ref = rms_by_region(si.continuity_residual(n_ref, j_ref, H_AU, DX_BOHR), tail)
    for i, r in enumerate(("bulk", "tail")):
        out[f"continuity_rms_{r}"] = model[i]
        out[f"reference_continuity_rms_{r}"] = ref[i]
        out[f"continuity_rms_ratio_{r}"] = model[i] / ref[i] if ref[i] > 0 else (math.nan if model[i] == 0 else math.inf)
    finite = d["finite"]
    flags = {
        "number_error": not finite or d["number_error"] > THRESHOLDS["number_error"],
        **{f"negative_mass_{r}": not finite or d["negative_mass"][r] > THRESHOLDS["negative_mass"]
           for r in ("bulk", "tail")},
        **{f"feasibility_{r}": not finite or d["feasibility"][r] > THRESHOLDS["feasibility"] for r in ("bulk", "tail")},
        **{f"continuity_l1_{r}": not finite or d["continuity_ratio"][r] > THRESHOLDS["continuity_ratio"]
           for r in ("bulk", "tail")},
        **{f"continuity_rms_{r}": not finite or out[f"continuity_rms_ratio_{r}"] > THRESHOLDS["continuity_ratio"]
           for r in ("bulk", "tail")},
    }
    return {"values": out, "flags": flags}


def history_epoch0(main: Path) -> dict:
    out = {}
    for run in sorted((main / "runs" / "E003" / "train").glob("e003-lr*")):
        if not (run / "history.json").is_file():
            continue
        e = json.loads((run / "history.json").read_text(encoding="utf-8"))[0]
        assert e["epoch"] == 0
        entry = {"rollout_validation": {k: e["rollout"]["validation"][k]
                                        for k in ("score", "median_R_n", "median_R_j", "nonfinite_trajectories")},
                 "physical_validation_median": {k: v["median"] for k, v in e["rollout"]["validation"]["physical"].items()},
                 "Z_absolute_median": {q: e["rollout"]["validation"]["Z_absolute"][q]["median"] for q in "nj"},
                 "Z_drift_max": {q: e["rollout"]["validation"]["Z_drift"][q]["max"] for q in "nj"}}
        for split in ("train", "validation"):
            entry[f"exact_{split}"] = {q: {k: e["exact"][split][q][k] for k in
                                           ("all", "quiet", "onset", "switch", "free", "share_switch_intervals")}
                                       for q in "nj"}
            entry[f"exact_{split}"]["loss"] = e["exact"][split]["loss"]
        if "train" in e["rollout"]:
            entry["rollout_train"] = {k: e["rollout"]["train"][k] for k in ("score", "median_R_n", "median_R_j")}
        out[run.name] = entry
    return out


def reference_branches(val: dict) -> dict:
    """Reference branch sizes ||q_actual(b+s) - q_alt(b+s)||_1 from the dataset alone, b = J."""
    fam, drv = np.asarray(val["family"]), np.asarray(val["drive"])
    out = {"trajectory_ids": [], **{f"reference_size_{q}_{s}": [] for q in "nj" for s in STEPS},
           "branch_point_max": 0.0}
    for t in np.flatnonzero(np.isin(drv, ("P", "D"))):
        partner = int(np.flatnonzero((fam == fam[t]) & (drv == ("C" if drv[t] == "P" else "L")))[0])
        A, J = int(val["A"][t]), int(val["J"][t])
        out["trajectory_ids"].append(val["trajectory_ids"][t])
        for q in "nj":
            actual, other = val[q][t], val[q][partner]
            alt = lambda k: other[k - A] if k >= A else other[0]   # sustained drive delayed by A
            out["branch_point_max"] = max(out["branch_point_max"],
                                          float(np.abs(actual[J] - alt(J)).max()))
            for s in STEPS:
                out[f"reference_size_{q}_{s}"].append(si._fsum(np.abs(actual[J + s] - alt(J + s))))
    return out


def phase_mine(main: Path, out_dir: Path) -> None:
    started = time.process_time()
    val = validation_stack(main)
    n_ref, j_ref = val["n"], val["j"]
    fam, drv, cls = list(val["family"]), list(val["drive"]), list(val["class"])
    families = list(dict.fromkeys(fam))
    fam_class = {f: c for f, c in zip(fam, cls)}
    strata = np.array([fam_class[f] for f in families])
    result: dict = {"families": families, "family_class": strata.tolist(),
                    "trajectory_ids": list(val["trajectory_ids"]), "seeds": {}}
    sites = si.tail_sites(n_ref, TAIL)
    result["tail_share"] = {"sites": float(sites[:, 1:].mean()), "links": float(si.tail_links(sites)[:, 1:].mean())}
    family_values = {q: [] for q in ("n", "j", "worse")}
    for seed in SEEDS:
        st = states(main, seed)
        n_hat, j_hat = st["n_auto"], st["j_auto"]
        checks = {"frame0_equals_reference": bool(np.array_equal(n_hat[:, 0], n_ref[:, 0])),
                  "j0_zero": bool((j_hat[:, 0] == 0).all()),
                  "nonfinite_trajectories": int((~(np.isfinite(n_hat).all(axis=(1, 2))
                                                   & np.isfinite(j_hat).all(axis=(1, 2)))).sum())}
        sc = si.score_split(n_hat, j_hat, n_ref, j_ref, fam, drv, RMIN)
        means = sc["family_means"]
        fam_n = np.array([means[f]["n"] for f in families])
        fam_j = np.array([means[f]["j"] for f in families])
        fam_w = np.array([sc["checkpoint"]["worst"][f] for f in families])
        for key, arr in (("n", fam_n), ("j", fam_j), ("worse", fam_w)):
            family_values[key].append(arr)
        intervals = {q: my_bootstrap(arr, strata) for q, arr in (("n", fam_n), ("j", fam_j), ("worse", fam_w))}
        phys = [physical_flags(n_hat[t], j_hat[t], n_ref[t], j_ref[t]) for t in range(len(fam))]
        flag_names = list(phys[0]["flags"])
        flag_counts = {k: int(sum(p["flags"][k] for p in phys)) for k in flag_names}
        flag_by_drive = {k: {d: int(sum(p["flags"][k] for p, dd in zip(phys, drv) if dd == d)) for d in "ZCPLD"}
                         for k in flag_names}
        result["seeds"][seed] = {
            "checks": checks,
            "R_n": [r["n"]["R"] for r in sc["records"]], "R_j": [r["j"]["R"] for r in sc["records"]],
            "numerator_n": [r["n"]["numerator"] for r in sc["records"]],
            "numerator_j": [r["j"]["numerator"] for r in sc["records"]],
            "denominator_n": [r["n"]["denominator"] for r in sc["records"]],
            "denominator_j": [r["j"]["denominator"] for r in sc["records"]],
            "absolute_n": [r["n"]["abs_error"] for r in sc["records"]],
            "absolute_j": [r["j"]["abs_error"] for r in sc["records"]],
            "drift_n": [r["n"]["drift"] for r in sc["records"]], "drift_j": [r["j"]["drift"] for r in sc["records"]],
            "family_R_n": fam_n, "family_R_j": fam_j, "family_R_worse": fam_w,
            "checkpoint_score": sc["checkpoint"]["score"],
            "median_R_n": si.median(fam_n.tolist()), "median_R_j": si.median(fam_j.tolist()),
            "intervals_own_bootstrap": intervals,
            "verdict_own": frozen_verdict(intervals["n"], intervals["j"]),
            "resolved_driven": {q: int(sum(r[q]["resolved"] for r in sc["records"] if r["drive"] != "Z")) for q in "nj"},
            "resolved_Z": {q: int(sum(r[q]["resolved"] for r in sc["records"] if r["drive"] == "Z")) for q in "nj"},
            "flag_counts": flag_counts, "flag_by_drive": flag_by_drive,
            "any_flag_rms": int(sum(any(v for k, v in p["flags"].items() if not k.startswith("continuity_l1"))
                                    for p in phys)),
            "any_bulk_flag_rms": int(sum(p["flags"]["number_error"] or p["flags"]["negative_mass_bulk"]
                                         or p["flags"]["feasibility_bulk"] or p["flags"]["continuity_rms_bulk"]
                                         for p in phys)),
            "physical_values": {k: [p["values"][k] for p in phys] for k in phys[0]["values"]},
        }
    pooled = {q: np.array([math.fsum(col) / len(SEEDS) for col in zip(*family_values[q])]) for q in family_values}
    pooled_intervals = {q: my_bootstrap(pooled[q], strata) for q in pooled}
    pooled_unstratified = {q: my_bootstrap(pooled[q], None) for q in pooled}
    result["pooled"] = {
        "family_R_n": pooled["n"], "family_R_j": pooled["j"], "family_R_worse": pooled["worse"],
        "median_R_n": si.median(pooled["n"].tolist()), "median_R_j": si.median(pooled["j"].tolist()),
        "checkpoint_score": si.median(pooled["worse"].tolist()),
        "intervals_own_bootstrap": pooled_intervals, "intervals_unstratified": pooled_unstratified,
        "verdict_own": frozen_verdict(pooled_intervals["n"], pooled_intervals["j"]),
        "per_class_median": {c: {q: si.median(pooled[q][strata == c].tolist()) for q in pooled} for c in CLASSES},
    }
    result["epoch0"] = history_epoch0(main)
    result["reference_branches"] = reference_branches(val)
    result["cpu_s"] = time.process_time() - started
    digest = write(out_dir / "mine.json", result)
    print(f"mine.json sha256 {digest}  cpu {result['cpu_s']:.1f} s")


# ---- phase 2: branches on the CPU with an own loop

def load_network(main: Path, seed: int):
    import torch
    from e3_model import Config, Model
    path = main / "runs" / "E003" / "train" / f"e003-lr1e-3-s{seed}" / "checkpoints" / "best.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    describe = saved["describe"]
    model = Model(Config(**describe["config"]), {k: describe["scales"][k] for k in
                                                 ("sigma_n", "sigma_j", "sigma_v", "s_n", "s_j")},
                  describe["scales"]["h_au"])
    model.load_state_dict(saved["model"])
    model.eval()
    return model, describe["scales"], int(saved["state"]["epoch"])


def my_propagate(model, scales: dict, n_prefix: np.ndarray, j_prefix: np.ndarray, v0: np.ndarray,
                 u: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Continue (B, m+1, ...) prefixes for `steps` frames. Rows and the update are built here in
    float64; only the network's forward call is shared with the evaluation."""
    import torch
    n_states, j_states = [n_prefix[:, k] for k in range(n_prefix.shape[1])], \
        [j_prefix[:, k] for k in range(j_prefix.shape[1])]
    m = n_prefix.shape[1] - 1
    rows = [np.concatenate([n_states[0], j_states[0], v0], -1)] + \
        [np.concatenate([n_states[k], j_states[k], v0 + u[:, k]], -1) for k in range(m + 1)]
    h, s_n, s_j = scales["h_au"], scales["s_n"], scales["s_j"]
    with torch.no_grad():
        for k in range(m, m + steps):
            x = torch.as_tensor(np.stack(rows, 1).astype(np.float32))
            z = model(x)[:, -1].double().numpy()
            n_next = n_states[-1] + h * s_n * z[:, :128]
            j_next = j_states[-1] + h * s_j * z[:, 128:]
            n_states.append(n_next)
            j_states.append(j_next)
            if k + 1 < m + steps:
                rows.append(np.concatenate([n_next, j_next, v0 + u[:, k + 1]], -1))
    return np.stack(n_states, 1), np.stack(j_states, 1)


def phase_branches(main: Path, out_dir: Path, seeds: list[int], rollout_rows: int) -> None:
    import torch
    torch.set_num_threads(1)
    val = validation_stack(main)
    fam, drv = np.asarray(val["family"]), np.asarray(val["drive"])
    rows = np.flatnonzero(np.isin(drv, ("P", "D")))
    result = {"trajectory_ids": [val["trajectory_ids"][t] for t in rows], "seeds": {}}
    for seed in seeds:
        t0 = time.process_time()
        model, scales, epoch = load_network(main, seed)
        entry: dict = {"epoch": epoch}
        # field change at b = J from the solver's prefix
        u_alt = {}
        for t in rows:
            partner = int(np.flatnonzero((fam == fam[t]) & (drv == ("C" if drv[t] == "P" else "L")))[0])
            J = int(val["J"][t])
            alt = val["u"][t].copy()
            alt[J:] = val["u"][partner][J]   # the sustained drive continues from J
            u_alt[t] = alt
        fc = {f"{kind}_{q}_{s}": np.full(rows.size, np.nan) for kind in ("model_size", "error") for q in "nj"
              for s in STEPS}
        ref = reference_branches(val)
        for J in sorted(set(int(val["J"][t]) for t in rows)):
            members = [i for i, t in enumerate(rows) if int(val["J"][t]) == J]
            ts = rows[members]
            out = {}
            for name, drive in (("actual", val["u"][ts]), ("alternative", np.stack([u_alt[t] for t in ts]))):
                out[name] = my_propagate(model, scales, val["n"][ts, :J + 1], val["j"][ts, :J + 1], val["v0"][ts],
                                         drive, max(STEPS))
            for qi, q in enumerate("nj"):
                for s in STEPS:
                    d_model = out["actual"][qi][:, J + s] - out["alternative"][qi][:, J + s]
                    partner_alt = []
                    for t in ts:
                        partner = int(np.flatnonzero((fam == fam[t]) & (drv == ("C" if drv[t] == "P" else "L")))[0])
                        A = int(val["A"][t])
                        partner_alt.append(val[q][partner][J + s - A])
                    d_ref = val[q][ts, J + s] - np.stack(partner_alt)
                    for i, mi in enumerate(members):
                        fc[f"model_size_{q}_{s}"][mi] = si._fsum(np.abs(d_model[i]))
                        fc[f"error_{q}_{s}"][mi] = si._fsum(np.abs(d_model[i] - d_ref[i])) / si._fsum(np.abs(d_ref[i]))
        entry["field_change"] = fc
        entry["reference_sizes"] = {k: v for k, v in ref.items() if k.startswith("reference_size")}
        # stability: solver prefix through m = J + 10, perturbation of frame m, min(30, K - m) steps
        x = np.asarray(val["x"], np.float64)
        sep = {q: np.full((rows.size, 31), np.nan) for q in "nj"}
        growth = {q: np.full(rows.size, np.nan) for q in "nj"}
        for m in sorted(set(int(val["J"][t]) + 10 for t in rows)):
            members = [i for i, t in enumerate(rows) if int(val["J"][t]) + 10 == m]
            ts = rows[members]
            count = min(30, 100 - m)
            n_given, j_given = val["n"][ts, :m + 1].copy(), val["j"][ts, :m + 1].copy()
            last_n, last_j = n_given[:, -1], j_given[:, -1]
            centre = (last_n * x).sum(-1, keepdims=True) / last_n.sum(-1, keepdims=True)
            dn = last_n * (x - centre)
            dn *= 1e-3 * np.abs(last_n).sum(-1, keepdims=True) / np.abs(dn).sum(-1, keepdims=True)
            shape = np.sqrt(np.abs(last_n[:, :-1] * last_n[:, 1:]))
            dj = shape * (1e-3 * np.abs(last_j).sum(-1, keepdims=True) / shape.sum(-1, keepdims=True))
            n_pert, j_pert = n_given.copy(), j_given.copy()
            n_pert[:, -1] += dn
            j_pert[:, -1] += dj
            base = my_propagate(model, scales, n_given, j_given, val["v0"][ts], val["u"][ts], count)
            moved = my_propagate(model, scales, n_pert, j_pert, val["v0"][ts], val["u"][ts], count)
            for qi, q in enumerate("nj"):
                gap = np.abs(moved[qi][:, m:] - base[qi][:, m:]).sum(-1)
                for i, mi in enumerate(members):
                    sep[q][mi, :count + 1] = gap[i]
                    growth[q][mi] = (gap[i, count] / gap[i, 0]) ** (1.0 / count)
        entry["stability"] = {"separation_n": sep["n"], "separation_j": sep["j"],
                              "growth_n": growth["n"], "growth_j": growth["j"]}
        # partial autonomous rollout from rest, as a check of the saved states
        pick = np.arange(min(rollout_rows, len(fam)))
        n_auto, j_auto = my_propagate(model, scales, val["n"][pick, :1], np.zeros((pick.size, 1, 127)),
                                      val["v0"][pick], val["u"][pick], 100)
        saved = states(main, seed)
        entry["rollout_check"] = {
            "rows": pick.tolist(),
            "max_abs_n": float(np.abs(n_auto - saved["n_auto"][pick]).max()),
            "max_abs_j": float(np.abs(j_auto - saved["j_auto"][pick]).max()),
            "max_rel_frame_n": float(np.max(np.abs(n_auto - saved["n_auto"][pick]).sum(-1)
                                            / np.abs(saved["n_auto"][pick]).sum(-1))),
            "first_step_max_abs_n": float(np.abs(n_auto[:, 1] - saved["n_auto"][pick, 1]).max())}
        entry["cpu_s"] = time.process_time() - t0
        result["seeds"][seed] = entry
        print(f"seed {seed}: cpu {entry['cpu_s']:.1f} s, rollout check {entry['rollout_check']}", flush=True)
    digest = write(out_dir / "branches.json", result)
    print(f"branches.json sha256 {digest}")


# ---- phase 3: compare with the evaluation

def rel(a, b) -> float:
    """Largest relative difference over entries finite in both; inf if the non-finite pattern differs."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if not (np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(np.isposinf(a), np.isposinf(b))):
        return math.inf
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return 0.0
    scale = np.maximum(np.abs(a[ok]), np.abs(b[ok]))
    diff = np.abs(a[ok] - b[ok])
    return float(np.max(np.where(scale > 0, diff / np.where(scale > 0, scale, 1), 0.0)))


def load_mine(out_dir: Path, name: str) -> dict:
    def back(v):
        if isinstance(v, dict):
            return {k: back(x) for k, x in v.items()}
        if isinstance(v, list):
            return [back(x) for x in v]
        return {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}.get(v, v) if isinstance(v, str) else v
    return back(json.loads((out_dir / name).read_text(encoding="utf-8")))


def phase_compare(main: Path, out_dir: Path) -> None:
    import e3_score as S
    ev_dir = main / "runs" / "E003" / "eval" / EVAL_ID
    mine = load_mine(out_dir, "mine.json")
    branches = load_mine(out_dir, "branches.json") if (out_dir / "branches.json").is_file() else None
    metrics = json.loads((E3 / "report-e003-001" / "metrics.json").read_text(encoding="utf-8"))
    run_metrics = json.loads((ev_dir / "metrics.json").read_text(encoding="utf-8"))
    record = json.loads((ev_dir / "record.json").read_text(encoding="utf-8"))
    num = lambda v: {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}.get(v, v) if isinstance(v, str) else v
    val = validation_stack(main)
    pd_rows = np.flatnonzero(np.isin(np.asarray(val["drive"]), ("P", "D")))
    j_plus_10 = np.asarray(val["J"])[pd_rows] + 10
    report: dict = {"metrics_committed_equals_run_copy": metrics == run_metrics,
                    "thresholds_sha256_matches": record["thresholds_sha256"]
                    == hashlib.sha256((HERE / "e3_thresholds.json").read_bytes()).hexdigest(),
                    "record": {k: record[k] for k in ("source_revision", "dirty", "split", "test_archives_opened",
                                                      "thresholds", "bootstrap", "stability", "branch_steps")},
                    "seeds": {}}
    worst = {}
    def note(key, value):
        worst[key] = max(worst.get(key, 0.0), value)
    for seed in SEEDS:
        run_id = f"e003-lr1e-3-s{seed}"
        with np.load(ev_dir / f"{run_id}.best.npz", allow_pickle=False) as a:
            ev = {k: a[k] for k in a.files}
        m = mine["seeds"][str(seed)]
        entry: dict = {}
        assert list(ev["validation.trajectory_ids"]) == mine["trajectory_ids"]
        assert list(ev["validation.family_ids"]) == mine["families"]
        assert list(ev["validation.family_class"]) == mine["family_class"]
        for key in ("R_n", "R_j", "numerator_n", "numerator_j", "denominator_n", "denominator_j", "absolute_n",
                    "absolute_j", "drift_n", "drift_j", "family_R_n", "family_R_j", "family_R_worse"):
            d = rel(ev[f"validation.{key}"], m[key])
            entry[key] = d
            note(key, d)
        seed_metrics = metrics["seeds"][run_id]["best"]["validation"]
        for key in ("checkpoint_score", "median_R_n", "median_R_j"):
            d = rel([num(seed_metrics[key])], [m[key]])
            entry[f"metrics.{key}"] = d
            note(f"metrics.{key}", d)
        # the evaluation's interval, rebuilt with e3_score.bootstrap on MY family values (wiring check)
        strata = np.array(mine["family_class"])
        for q, key in (("n", "interval_R_n"), ("j", "interval_R_j"), ("worse", "interval_score")):
            lo, hi = S.bootstrap(np.array(m[f"family_R_{q}"]), strata, np.median, record["bootstrap"]["resamples"],
                                 record["bootstrap"]["seed"])
            ivm = seed_metrics[key]
            d = rel([num(ivm["low"]), num(ivm["high"])], [lo, hi])
            entry[f"{key}.rebuilt"] = d
            note(f"{key}.rebuilt", d)
            own = m["intervals_own_bootstrap"][q]
            entry[f"{key}.own_bootstrap"] = {"eval": [num(ivm["low"]), num(ivm["high"])], "own": [own["low"], own["high"]]}
        entry["verdict_eval"] = seed_metrics["verdict"]["beats_frozen"]
        entry["verdict_own"] = m["verdict_own"]
        # physical flags: the evaluation's per-trajectory flags against mine (RMS aggregate, as it uses)
        flag_map = {"number_error": "number_error", "negative_mass_bulk": "negative_mass_bulk",
                    "negative_mass_tail": "negative_mass_tail", "feasibility_bulk": "feasibility_bulk",
                    "feasibility_tail": "feasibility_tail", "continuity_bulk": "continuity_rms_bulk",
                    "continuity_tail": "continuity_rms_tail"}
        flags = {}
        for ek, mk in flag_map.items():
            evf = ev[f"physical.flag_{ek}"]
            flags[ek] = {"eval": int(evf.sum()), "mine": m["flag_counts"][mk],
                         "metrics": metrics["seeds"][run_id]["best"]["physical"]["flags"][ek]["count"]}
        flags["continuity_l1_bulk"] = {"mine": m["flag_counts"]["continuity_l1_bulk"]}
        flags["continuity_l1_tail"] = {"mine": m["flag_counts"]["continuity_l1_tail"]}
        entry["flags"] = flags
        entry["any_flag"] = {"eval": metrics["seeds"][run_id]["best"]["physical"]["any_flag"], "mine": m["any_flag_rms"]}
        pv = m["physical_values"]
        for ek, mk in (("model_number_error", "number_error"), ("model_negative_mass_bulk", "negative_mass_bulk"),
                       ("model_negative_mass_tail", "negative_mass_tail"),
                       ("model_feasibility_violations_bulk", "feasibility_bulk"),
                       ("model_feasibility_violations_tail", "feasibility_tail"),
                       ("model_continuity_rms_bulk", "continuity_rms_bulk"),
                       ("model_continuity_rms_tail", "continuity_rms_tail"),
                       ("reference_continuity_rms_bulk", "reference_continuity_rms_bulk"),
                       ("reference_continuity_rms_tail", "reference_continuity_rms_tail")):
            d = rel(ev[f"physical.{ek}"], pv[mk])
            entry[f"physical.{ek}"] = d
            note(f"physical.{ek}", d)
        # field change and stability against my CPU recomputation, where it exists
        if branches is not None and str(seed) in branches["seeds"]:
            b = branches["seeds"][str(seed)]
            assert list(ev["field_change.trajectory_ids"]) == branches["trajectory_ids"]
            for s in STEPS:
                for q in "nj":
                    entry[f"field_change.reference_size_{q}_{s}"] = rel(ev[f"field_change.reference_size_{q}_{s}"],
                                                                         b["reference_sizes"][f"reference_size_{q}_{s}"])
                    entry[f"field_change.model_size_{q}_{s}"] = rel(ev[f"field_change.model_size_{q}_{s}"],
                                                                     b["field_change"][f"model_size_{q}_{s}"])
                    entry[f"field_change.error_{q}_{s}"] = rel(ev[f"field_change.error_{q}_{s}"],
                                                                b["field_change"][f"error_{q}_{s}"])
            assert list(ev["stability.trajectory_ids"]) == branches["trajectory_ids"]
            for q in "nj":
                entry[f"stability.separation_{q}"] = rel(ev[f"stability.separation_{q}"],
                                                         b["stability"][f"separation_{q}"])
                entry[f"stability.growth_{q}"] = rel(ev[f"stability.growth_{q}"], b["stability"][f"growth_{q}"])
            entry["stability.start_is_J_plus_10"] = bool(np.array_equal(ev["stability.start"], j_plus_10))
            entry["stability.steps_is_min_30"] = bool(np.array_equal(ev["stability.steps"],
                                                                     np.minimum(30, 100 - j_plus_10)))
            entry["rollout_check"] = b["rollout_check"]
        report["seeds"][seed] = entry
    # reference sizes are model-free: compare for every seed
    report["reference_branch_sizes"] = {}
    for seed in SEEDS:
        with np.load(ev_dir / f"e003-lr1e-3-s{seed}.best.npz", allow_pickle=False) as a:
            report["reference_branch_sizes"][seed] = max(
                rel(a[f"field_change.reference_size_{q}_{s}"], mine["reference_branches"][f"reference_size_{q}_{s}"])
                for q in "nj" for s in STEPS)
    # pooled
    with np.load(ev_dir / "pooled.npz", allow_pickle=False) as a:
        pooled_ev = {k: a[k] for k in a.files}
    p = mine["pooled"]
    pm = metrics["pooled"]
    report["pooled"] = {
        **{k: rel(pooled_ev[k], p[k]) for k in ("family_R_n", "family_R_j", "family_R_worse")},
        **{k: rel([num(pm[k])], [p[k]]) for k in ("median_R_n", "median_R_j", "checkpoint_score")},
        "verdict_eval": pm["verdict"], "verdict_own": p["verdict_own"],
        "intervals": {key: {"eval": [num(pm[key]["low"]), num(pm[key]["high"])],
                            "own_stratified": [p["intervals_own_bootstrap"][q]["low"], p["intervals_own_bootstrap"][q]["high"]],
                            "own_unstratified": [p["intervals_unstratified"][q]["low"], p["intervals_unstratified"][q]["high"]],
                            "rebuilt_with_e3_score": list(S.bootstrap(np.array(p[f"family_R_{q}"]),
                                                                      np.array(mine["family_class"]), np.median,
                                                                      record["bootstrap"]["resamples"],
                                                                      record["bootstrap"]["seed"]))}
                      for key, q in (("interval_R_n", "n"), ("interval_R_j", "j"), ("interval_score", "worse"))},
        "per_class_counts": pm["interval_R_n"].get("per_class"),
        "seed_medians_eval": pm["seed_medians"],
    }
    report["worst_relative_difference"] = worst
    digest = write(out_dir / "compare.json", report)
    print(f"compare.json sha256 {digest}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main", type=Path, required=True, help="The main checkout, which holds runs/")
    parser.add_argument("--out", type=Path, required=True, help="A scratch directory for the JSON outputs")
    parser.add_argument("--phase", choices=("mine", "branches", "compare"), required=True)
    parser.add_argument("--seeds", type=int, nargs="*", default=[42, 44])
    parser.add_argument("--rollout-rows", type=int, default=10)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "mine":
        phase_mine(args.main, args.out)
    elif args.phase == "branches":
        phase_branches(args.main, args.out, args.seeds, args.rollout_rows)
    else:
        phase_compare(args.main, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
