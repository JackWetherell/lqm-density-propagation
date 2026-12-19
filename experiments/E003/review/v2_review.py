"""The reviewer's scoring of Dataset v2 against its predictions, and corruptions of the check.

Written by claude-numerics after `review/v2_predictions.md` (SHA-256 a08b788b...1703, commit
087acfa) and the reviewer's route `v2_independent.py` were committed, and after reading
`v2_check.py` (ec842e0). Three commands, each writing only below ``--out`` (a scratch directory):

    python experiments/E003/review/v2_review.py score --run <run-dir> --out <scratch>
    python experiments/E003/review/v2_review.py corrupt --run <run-dir> --out <scratch>
    python experiments/E003/review/v2_review.py cli --run <run-dir> --out <scratch> \
        --official <outcome.json>

``score`` evaluates every guard of the predictions on the run's own arrays. Training and validation
families get values; test families get pass or fail counts only. No test-family value, worst case or
family name is printed or written, and the reviewer's route is not run on any test family.

``corrupt`` copies three training families' archives into ``--out``, plants each fault of
`EXPECTED` on a fresh copy, runs `v2_check.check` in process on a family-filtered table, and
compares the failing checks with the expectation frozen below. It also runs the reviewer's
reference-free guards on each corrupted family.

``cli`` copies the whole run into ``--out``, runs the real command on the unmodified copy (which
must reproduce the official outcome value for value), then plants K22 and runs the command again.

Hartree atomic units. Nothing here edits the run, the checker or the reviewer's route.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

E003 = Path(__file__).resolve().parents[1]
for _path in (E003, E003.parent / "E001"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import v2_check  # noqa: E402
import v2_independent as v2  # noqa: E402

DX = v2.DX_BOHR
H = v2.H_BASE_AU
DRIVES = v2.DRIVES
SAMPLE_FAMILIES = ("V1S001", "V1D001", "V1A002")  # training: single, symmetric, asymmetric
VALUE_CHECKS = ("grid_and_drive", "two_routes", "number", "initial_state", "stationarity",
                "timing", "delay_identities")
ALL_OF_FAMILY = frozenset({"integrity", *VALUE_CHECKS})

# Expected failing checks of v2_check for each planted fault, frozen after reading the checker and
# before the first corruption ran (scratch copy hashed 29885be5...2856 at 2026-12-19T08:23:35Z).
EXPECTED: dict[str, frozenset[str]] = {
    "K00": frozenset(),
    "K01": frozenset({"grid_and_drive"}),
    "K02": frozenset({"two_routes"}),
    "K03": frozenset({"number"}),
    "K04": frozenset({"initial_state"}),
    "K05": frozenset({"stationarity"}),
    "K06": frozenset({"timing"}),
    "K07": frozenset({"delay_identities"}),
    "K08": ALL_OF_FAMILY,
    "K09": frozenset({"no_state_on_disk"}),
    "K10": frozenset({"drive_table"}),
    "K11": frozenset({"two_routes", "delay_identities"}),
    "K12": frozenset({"grid_and_drive"}),
    "K13": frozenset({"two_routes", "timing", "delay_identities"}),
    "K14": frozenset({"two_routes", "timing", "delay_identities"}),
    "K15": frozenset({"two_routes", "number"}),
    "K16": ALL_OF_FAMILY,
    "K17": ALL_OF_FAMILY,
    "K18": ALL_OF_FAMILY,
    "K19": ALL_OF_FAMILY,
    "K20": ALL_OF_FAMILY,
    "K21": frozenset({"two_routes"}),
    "K22": frozenset({"grid_and_drive", "two_routes"}),
    "K23": frozenset({"two_routes"}),
    "K24": frozenset({"grid_and_drive", "two_routes"}),
    "K25": frozenset({"grid_and_drive", "two_routes"}),
    "K26": frozenset({"two_routes"}),
    "K27": frozenset({"grid_and_drive", "two_routes"}),
    "K28": frozenset({"grid_and_drive", "two_routes"}),
    "M01": frozenset(),  # stored diagnostics are not compared: expected to pass, a gap
    "M02": frozenset(),  # a real non-square array beside the archives: expected to pass, a gap
    "M03": frozenset(),  # a valid archive outside the manifest: expected to pass, a gap
    "M05": frozenset(),  # another run ID inside one archive: expected to pass, a gap
}
DESCRIPTION: dict[str, str] = {
    "K00": "control, no change",
    "K01": "V1S001 Z: u[50, 64] += 2e-12",
    "K02": "V1S001: j -> -j in all five drives",
    "K03": "V1D001 L: n[50:] *= 1 - 2e-10",
    "K04": "V1S001 L: j[0, 63] = 2e-14",
    "K05": "V1D001: n[0] moved by 6e-11 in all drives, Z n[50] moved back",
    "K06": "V1D001: P n[A] and Z n[A] moved 6e-11 in opposite senses",
    "K07": "V1D001: P n[A+10] and C n[10] moved 6e-11 in opposite senses",
    "K08": "V1S001 Z: E_kin[0] += 1e-3 with the manifest hash left stale",
    "K09": "complex random (128,) .npy added to the run directory",
    "K10": "frozen drive table: a_au of V1S001 + 1e-11",
    "K11": "F1': V1S001 P: j -> -j",
    "K12": "F2a: V1S001 P: stored u one row late, trajectory right",
    "K13": "F2b: V1S001 P: propagated one row late, stored u right",
    "K14": "F2c: V1S001 P: propagated one row early, stored u right",
    "K15": "F3a: V1S001 C: n[50:] *= 1 - 1e-3",
    "K16": "F4a: V1A002 C: archive truncated to half its bytes",
    "K17": "F4b: V1A002 C: key E_kin removed",
    "K18": "F4c: V1A002 C: n[70, 40] = NaN",
    "K19": "F4d: V1A002 C: n stored as float32",
    "K20": "F4e: V1A002 C: archive deleted",
    "K21": "F5a: V1A002 L, D: G_R and G_L swapped in the propagation, stored u right",
    "K22": "F5b: V1A002 L, D: G_R and G_L swapped in stored u and propagation",
    "K23": "F6a: V1A002 L, D: bump 0.08 Ha in the propagation, stored u right",
    "K24": "F6b: V1A002 L, D: bump 0.08 Ha in stored u and propagation",
    "K25": "F6b': V1A002 L, D: bump 0.18 Ha in stored u and propagation",
    "K26": "F7: V1S001: j moved one link to the right in all five drives",
    "K27": "V1S001 C, P: slope s F instead of 2 s F, stored and propagated",
    "K28": "V1S001 P: field never switched off, stored and propagated",
    "M01": "V1S001 C: E_kin += 1 Ha and X -> -X",
    "M02": "random real (101, 256) .npy and .npz with non-contract names in the run directory",
    "M03": "extra valid archive V1S001.1e.v2h050.Z outside the manifest",
    "M05": "V1S001 Z: run_id field set to v2-h100-999",
}


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------


def load_record(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / "record.json").read_text(encoding="utf-8"))


def archive_path(run_dir: Path, record: dict, family_id: str, drive_id: str) -> Path:
    entries = [e for e in record["manifest"]
               if e["family_id"] == family_id and e["drive_id"] == drive_id]
    if len(entries) != 1:
        raise KeyError(f"{family_id} {drive_id}: {len(entries)} manifest entries")
    return Path(run_dir) / "trajectories" / entries[0]["file"]


def load_family(run_dir: Path, record: dict, family_id: str) -> dict[str, dict]:
    out = {}
    for drive_id in DRIVES:
        with np.load(archive_path(run_dir, record, family_id, drive_id), allow_pickle=False) as z:
            out[drive_id] = {key: z[key] for key in z.files}
    return out


# --------------------------------------------------------------------------------------------
# Guards of the predictions on one family's archives (sections 3 to 6)
# --------------------------------------------------------------------------------------------


def expectation(n: np.ndarray, f: np.ndarray) -> np.ndarray:
    return DX * (n @ f)


def commutator_moments(x: np.ndarray, potential: np.ndarray, psi: np.ndarray) -> tuple:
    """Return <ad_H^m X> for m = 2, 3, 4 and the magnitude scale of the m = 3 sum."""

    def apply(v):
        out = (1.0 / DX**2 + potential) * v
        out[:-1] -= v[1:] / (2.0 * DX**2)
        out[1:] -= v[:-1] / (2.0 * DX**2)
        return out

    powers = [psi]
    for _ in range(4):
        powers.append(apply(powers[-1]))

    def terms(m):
        return [math.comb(m, k) * (-1) ** k * DX * float(np.dot(powers[m - k] * x, powers[k]))
                for k in range(m + 1)]

    third = terms(3)
    return math.fsum(terms(2)), math.fsum(third), math.fsum(terms(4)), sum(map(abs, third))


def kinetic_expectation(psi: np.ndarray) -> float:
    t_psi = psi / DX**2
    t_psi[:-1] -= psi[1:] / (2 * DX**2)
    t_psi[1:] -= psi[:-1] / (2 * DX**2)
    return float(DX * np.dot(psi, t_psi))


def energy_from_n_j(n: np.ndarray, j: np.ndarray, potential: np.ndarray) -> float:
    bond = v2.bond_real_part(n, j, DX)
    return float((DX * n.sum() - DX * bond.sum()) / DX**2 + DX * np.dot(potential, n))


def family_guards(family_id: str, arc: dict[str, dict]) -> dict[str, float]:
    """Every reference-free guard of the predictions on one family. Values, keyed by name."""
    p = v2.drive_parameters(family_id)
    s, a_idx, j_idx = p["s"], p["A"], p["J"]
    n = {d: arc[d]["n"] for d in DRIVES}
    j = {d: arc[d]["j_link"] for d in DRIVES}
    u = {d: arc[d]["u"] for d in DRIVES}
    x, v0 = arc["Z"]["x"], arc["Z"]["v0"]
    zero = np.zeros(127)
    span, shifted = slice(a_idx, j_idx + 1), slice(0, j_idx - a_idx + 1)
    g = {}
    g["number"] = max(float(np.abs(DX * n[d].sum(1) - 1).max()) for d in DRIVES)
    g["z_drift_n"] = float(np.abs(n["Z"] - n["Z"][0]).max())
    g["z_drift_j"] = float(np.abs(j["Z"]).max())
    g["j0"] = max(float(np.abs(j[d][0]).max()) for d in DRIVES)
    g["frame0_common"] = float(all(np.array_equal(n[d][0], n["Z"][0]) for d in DRIVES))
    g["delay"] = max(float(np.abs(n["P"][span] - n["C"][shifted]).max()),
                     float(np.abs(j["P"][span] - j["C"][shifted]).max()),
                     float(np.abs(n["D"][span] - n["L"][shifted]).max()),
                     float(np.abs(j["D"][span] - j["L"][shifted]).max()))
    g["pre_switch"] = max(max(float(np.abs(n[d][: a_idx + 1] - n["Z"][: a_idx + 1]).max()),
                              float(np.abs(j[d][: a_idx + 1] - j["Z"][: a_idx + 1]).max()))
                          for d in ("P", "D"))
    g["break_P"] = abs(DX * float((j["P"][j_idx + 1] - j["C"][j_idx + 1 - a_idx]).sum()))
    g["feasibility"] = max(float(((DX * j[d]) ** 2 - n[d][:, :-1] * n[d][:, 1:]).max())
                           for d in DRIVES)

    def ratio(d, k0, j_old, du):
        return v2.switch_response_ratio(n[d][k0], j[d][k0], j[d][k0 + 1], j_old, du, H, DX)

    g["R1_C"] = ratio("C", 0, zero, u["C"][0])
    g["R1_L"] = ratio("L", 0, zero, u["L"][0])
    g["R1_P"] = ratio("P", a_idx, zero, u["P"][a_idx] - u["P"][a_idx - 1])
    g["R1_D"] = ratio("D", a_idx, zero, u["D"][a_idx] - u["D"][a_idx - 1])
    g["R2_P"] = ratio("P", j_idx, j["C"][j_idx + 1 - a_idx], u["P"][j_idx] - u["P"][j_idx - 1])
    g["R2_D"] = ratio("D", j_idx, j["L"][j_idx + 1 - a_idx], u["D"][j_idx] - u["D"][j_idx - 1])
    g["kick_P_sign_ok"] = float(np.sign((j["P"][j_idx + 1] - j["C"][j_idx + 1 - a_idx]).sum())
                                == s)
    g["kick_D_sign_ok"] = float((j["D"][j_idx + 1] - j["L"][j_idx + 1 - a_idx]).sum() > 0)
    for d in ("C", "P", "L", "D"):
        g[f"rho_{d}"] = v2.continuity_ratio(n[d], j[d], H, DX)
        g[f"rho_rev_{d}"] = v2.continuity_ratio(n[d], -j[d], H, DX)
    bond = np.sqrt(n["C"][0][:-1] * n["C"][0][1:])
    resolved = bond > 1e-8
    g["C_link_sign_wrong"] = float(np.sum(np.sign(j["C"][1][resolved]) != -s))
    g["C_total_sign_ok"] = float(np.sign(j["C"][1].sum()) == -s)
    left_of, right_of = x[1:] < p["c_right_bohr"], x[:-1] > p["c_right_bohr"]
    g["L_link_sign_wrong"] = float(np.sum((resolved & left_of) & (j["L"][1] >= 0))
                                   + np.sum((resolved & right_of) & (j["L"][1] <= 0)))
    g["L_total_negative"] = float(j["L"][1].sum() < 0)
    # Energy inequalities with stored n and stored u (section 3.11).
    g1 = expectation(n["C"], u["C"][0]) - expectation(n["C"][0], u["C"][0])
    g2 = expectation(n["P"][span], u["P"][a_idx]) - expectation(n["P"][0], u["P"][a_idx])
    g3 = expectation(n["L"], u["L"][0]) - expectation(n["L"][0], u["L"][0])
    g4a = expectation(n["D"][span], u["D"][a_idx]) - expectation(n["D"][0], u["D"][a_idx])
    g4b = (expectation(n["D"][j_idx:], u["D"][j_idx]) - expectation(n["D"][0], u["D"][a_idx])
           - expectation(n["D"][j_idx], u["D"][j_idx] - u["D"][a_idx]))
    for name, values in (("G1", g1), ("G2", g2), ("G3", g3), ("G4", np.r_[g4a, g4b])):
        g[f"{name}_max"], g[f"{name}_min"] = float(values.max()), float(values.min())
    # First step against its series to h^3, from n[0], v0 and u[0] (section 4.1).
    psi0 = np.sqrt(n["Z"][0])
    for d in ("C", "L"):
        ad2, ad3, ad4, scale3 = commutator_moments(x, v0 + u[d][0], psi0)
        series = -H * ad2 + H**3 / 6.0 * ad4
        g[f"series_{d}"] = abs(DX * float(j[d][1].sum()) - series) / abs(series)
        g[f"ad3_{d}"] = abs(ad3) / scale3
    # Sizes of section 4.3.
    t_kin = kinetic_expectation(psi0)
    g["C_sumj1"] = abs(DX * float(j["C"][1].sum()))
    g["C_sumj1_rule"] = g["C_sumj1"] / (abs(p["slope_ha_per_bohr"]) * H * (1 - DX**2 * t_kin))
    g["C_maxj1"] = float(np.abs(j["C"][1]).max())
    g["C_maxdn1"] = float(np.abs(n["C"][1] - n["C"][0]).max())
    g["L_sumj1"] = abs(DX * float(j["L"][1].sum()))
    g["L_maxdn1"] = float(np.abs(n["L"][1] - n["L"][0]).max())
    g["PD_repeat_CL"] = max(float(np.abs(j["P"][a_idx + 1] - j["C"][1]).max()),
                            float(np.abs(j["D"][a_idx + 1] - j["L"][1]).max()))
    # Energy rebuilt from stored (n, j), constant on each run of identical rows (section 10).
    worst = 0.0
    for d in DRIVES:
        for start, stop in v2._route.constant_runs(u[d]):
            e = [energy_from_n_j(n[d][m], j[d][m], v0 + u[d][start])
                 for m in range(start, stop + 1)]
            worst = max(worst, float(np.abs(np.array(e) - e[0]).max()))
    g["energy_nj"] = worst
    # Mirror (symmetric families only).
    if v2.family(family_id).family_class == "symmetric":
        g["mirror_n0"] = float(np.abs(n["Z"][0] - n["Z"][0][::-1]).max())
        g["mirror_Z"] = max(float(np.abs(n["Z"] - n["Z"][:, ::-1]).max()),
                            float(np.abs(j["Z"] + j["Z"][:, ::-1]).max()))
    return g


# Pass rules: (key, predicate, frozen range or tolerance as text). Used for every split; for test
# families only the boolean survives.
def _range(lo, hi):
    return lambda v: lo <= v <= hi


def pass_rules(family_class: str) -> dict[str, tuple]:
    single = family_class == "single"
    rules = {
        "number": (lambda v: v <= 1e-10, "<= 1e-10"),
        "z_drift_n": (lambda v: v <= 1e-10, "<= 1e-10"),
        "z_drift_j": (lambda v: v <= 1e-10, "<= 1e-10"),
        "j0": (lambda v: v == 0.0, "== 0"),
        "frame0_common": (lambda v: v == 1.0, "bitwise"),
        "delay": (lambda v: v <= 1e-10, "<= 1e-10"),
        "pre_switch": (lambda v: v <= 1e-10, "<= 1e-10"),
        "break_P": (_range(3.9e-3, 1.0e-2), "[3.9e-3, 1.0e-2]"),
        "feasibility": (lambda v: v <= 1e-14, "<= 1e-14"),
        "R1_C": ((_range(0.995, 0.9995), "[0.995, 0.9995]") if single
                 else (_range(0.994, 1.001), "[0.994, 1.001]")),
        "R1_L": (_range(0.98, 1.02), "[0.98, 1.02]"),
        "R2_P": (_range(0.99, 1.01), "[0.99, 1.01]"),
        "R2_D": (_range(0.95, 1.05), "[0.95, 1.05]"),
        "kick_P_sign_ok": (lambda v: v == 1.0, "sign +s"),
        "kick_D_sign_ok": (lambda v: v == 1.0, "positive"),
        "C_link_sign_wrong": (lambda v: v == 0.0, "0 links"),
        "C_total_sign_ok": (lambda v: v == 1.0, "sign -s"),
        "L_link_sign_wrong": (lambda v: v == 0.0, "0 links"),
        "L_total_negative": (lambda v: v == 1.0, "negative"),
        "series_C": (lambda v: v <= 1e-4, "<= 1e-4"),
        "series_L": (lambda v: v <= 1e-4, "<= 1e-4"),
        "ad3_C": (lambda v: v <= 1e-12, "<= 1e-12 of scale"),
        "ad3_L": (lambda v: v <= 1e-12, "<= 1e-12 of scale"),
        "C_sumj1": (_range(3.9e-3, 1.0e-2), "[3.9e-3, 1.0e-2]"),
        "C_sumj1_rule": (_range(0.99, 1.01), "[0.99, 1.01]"),
        "C_maxj1": (_range(8e-4, 8.5e-3), "[8e-4, 8.5e-3]"),
        "C_maxdn1": ((_range(8.7e-5, 4.4e-4), "[8.7e-5, 4.4e-4]") if single
                     else (_range(3e-5, 1e-3), "[3e-5, 1e-3]")),
        "L_sumj1": ((_range(3e-3, 9e-3), "[3e-3, 9e-3]") if single
                    else (_range(1e-4, 1e-2), "[1e-4, 1e-2]")),
        "L_maxdn1": (_range(1e-4, 3e-3), "[1e-4, 3e-3]"),
        "PD_repeat_CL": (lambda v: v <= 1e-10, "<= 1e-10"),
        "energy_nj": (lambda v: v <= 1e-6, "<= 1e-6"),
        "mirror_n0": (lambda v: v <= 1e-10, "<= 1e-10"),
        "mirror_Z": (lambda v: v <= 1e-10, "<= 1e-10"),
    }
    for d in ("C", "P", "L", "D"):
        rules[f"rho_{d}"] = (_range(2e-4, 3e-2), "[2e-4, 3e-2]")
        rules[f"rho_rev_{d}"] = (_range(1.9, 2.1), "[1.9, 2.1]")
    for name in ("G1", "G2", "G3", "G4"):
        rules[f"{name}_max"] = (lambda v: v <= 1e-10, "<= 1e-10")
    return rules


def guard_passes(family_id: str, guards: dict[str, float]) -> dict[str, bool]:
    rules = pass_rules(v2.family(family_id).family_class)
    return {key: bool(rules[key][0](value)) for key, value in guards.items() if key in rules}


# --------------------------------------------------------------------------------------------
# Comparison with the reviewer's route (training and validation only)
# --------------------------------------------------------------------------------------------


def two_route_measures(family_id: str, arc: dict[str, dict]) -> dict[str, dict]:
    """Candidate against the reviewer's spectral route, every drive. Never for a test family."""
    if v2.family(family_id).split == "test":
        raise ValueError("The reviewer's route is not run on test families in this review")
    out = {}
    for d in DRIVES:
        a = arc[d]
        case = v2.inputs(family_id, d)
        mine = v2._route.one_electron_spectral(case["x"], case["v0"], case["u"], H)
        dn = np.abs(a["n"] - mine["n"])
        dj = np.abs(a["j_link"] - mine["j_link"])
        per_frame_n = dn.max(axis=1)
        k_n = int(per_frame_n.argmax())
        m = {
            "inputs": max(float(np.abs(a[key] - case[key]).max()) for key in ("x", "t", "v0", "u")),
            "dn_max": float(dn.max()), "dn_frame0": float(per_frame_n[0]), "dn_argframe": k_n,
            "dn_series": [float(per_frame_n[k]) for k in (0, 1, 2, 5, 10, 25, 50, 75, 100)],
            "dj_max": float(dj.max()), "dj_argframe": int(dj.max(axis=1).argmax()),
            "dj_frame1": float(dj[1].max()),
        }
        for key in ("norm2", "X", "X2", "N_left", "E_kin", "E_int"):
            m[f"diag_{key}"] = float(np.abs(a[key] - mine[key]).max())
        recomputed = {"norm2": DX * a["n"].sum(1), "X": DX * a["n"] @ a["x"],
                      "X2": DX * a["n"] @ a["x"] ** 2,
                      "N_left": DX * a["n"][:, a["x"] < 0].sum(1)}
        for key, value in recomputed.items():
            m[f"self_{key}"] = float(np.abs(a[key] - value).max())
        out[d] = m
    return out


def score(run_dir: Path, out_dir: Path) -> dict:
    record = load_record(run_dir)
    fams = [f for f in v2.families()]
    values: dict[str, dict] = {}
    routes: dict[str, dict] = {}
    test_counts: dict[str, list[int]] = {}
    for fam in fams:
        arc = load_family(run_dir, record, fam.family_id)
        guards = family_guards(fam.family_id, arc)
        if fam.split == "test":
            for key, ok in guard_passes(fam.family_id, guards).items():
                counts = test_counts.setdefault(key, [0, 0])
                counts[0 if ok else 1] += 1
            del guards, arc
            continue
        values[fam.family_id] = guards
        routes[fam.family_id] = two_route_measures(fam.family_id, arc)
    result = {"run_id": record["run_id"], "values": values, "routes": routes,
              "test_pass_fail": test_counts}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "score.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def summarise(result: dict) -> str:
    """Markdown tables of held and missed counts by split. Test: counts only."""
    lines = ["| Guard | Frozen | Train held | Validation held | Test pass / fail |",
             "| --- | --- | --- | --- | --- |"]
    ruled = set(pass_rules("single")) | set(pass_rules("symmetric"))
    keys = sorted(({k for g in result["values"].values() for k in g}
                   | set(result["test_pass_fail"])) & ruled)
    for key in keys:
        cells = []
        frozen = ""
        for split in ("train", "validation"):
            held = total = 0
            for fid, g in result["values"].items():
                fam = v2.family(fid)
                if fam.split != split or key not in g:
                    continue
                rule, text = pass_rules(fam.family_class)[key]
                frozen = frozen or text
                total += 1
                held += bool(rule(g[key]))
            cells.append(f"{held}/{total}")
        test = result["test_pass_fail"].get(key, [0, 0])
        if key.startswith("R1_C") or key in ("C_maxdn1", "L_sumj1"):
            frozen = "by class"
        lines.append(f"| `{key}` | {frozen} | {cells[0]} | {cells[1]} | {test[0]} / {test[1]} |")
    return "\n".join(lines)


def extremes(result: dict) -> dict:
    """Largest and smallest value of each guard over training and validation, with the family."""
    out = {}
    keys = sorted({k for g in result["values"].values() for k in g})
    for key in keys:
        pairs = [(g[key], fid) for fid, g in result["values"].items() if key in g]
        lo, hi = min(pairs), max(pairs)
        out[key] = {"min": lo[0], "min_family": lo[1], "max": hi[0], "max_family": hi[1]}
    return out


# --------------------------------------------------------------------------------------------
# Corruptions
# --------------------------------------------------------------------------------------------


def _save(path: Path, arrays: dict) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _subset(run_dir: Path, root: Path, families: tuple[str, ...]) -> tuple[Path, Path, list]:
    """Copy the families' archives and a filtered record, table and reviewer table."""
    if root.exists():
        shutil.rmtree(root)
    record = load_record(run_dir)
    sub_run = root / record["run_id"]
    (sub_run / "trajectories").mkdir(parents=True)
    keep = [e for e in record["manifest"] if e["family_id"] in families]
    for entry in keep:
        shutil.copy2(Path(run_dir) / "trajectories" / entry["file"],
                     sub_run / "trajectories" / entry["file"])
    sub_record = dict(record, manifest=keep)
    (sub_run / "record.json").write_text(json.dumps(sub_record, indent=1) + "\n", encoding="utf-8")
    with (E003 / "v2_drives.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["id"] in families]
    table = root / "v2_drives_subset.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=v2_check.TABLE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    reviewer = [row for row in v2.drive_table() if row["id"] in families]
    return sub_run, table, reviewer


def _rewrite(run: Path, family_id: str, drive_id: str, edit, *, update_manifest: bool = True):
    record = load_record(run)
    path = archive_path(run, record, family_id, drive_id)
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    arrays = edit(arrays) or arrays
    _save(path, arrays)
    if update_manifest:
        for entry in record["manifest"]:
            if entry["file"] == path.name:
                entry["sha256"], entry["n_bytes"] = _sha(path), path.stat().st_size
        (run / "record.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def _propagated(family_id: str, drive_id: str, u_prop: np.ndarray, frame0: dict):
    """n and j of the reviewer's route under u_prop, with frame 0 set to the run's own frame 0."""
    case = v2.inputs(family_id, drive_id)
    n, j = v2.propagate(case["x"], case["v0"], u_prop, H)
    n[0], j[0] = frame0["n"][0], frame0["j_link"][0]
    return n, j


def _move(n_frame: np.ndarray, sense: float, delta: float = 6e-11, site: int = 63) -> None:
    n_frame[site] += sense * delta
    n_frame[site + 1] -= sense * delta


def plant(name: str, run: Path, table: Path) -> None:  # noqa: C901 (one branch per fault)
    """Apply one fault of `EXPECTED` to the subset copy."""
    params = {fid: v2.drive_parameters(fid) for fid in SAMPLE_FAMILIES}
    record = load_record(run)
    x = v2.grid()

    def set_key(key, fn):
        def edit(a):
            a[key] = fn(a[key])
        return edit

    def swap_or_scale(fid, drive_id, kind):
        p = params[fid]
        right, left = v2.bump(x, p["c_right_bohr"]), v2.bump(x, p["c_left_bohr"])
        if kind == "swap":
            right, left = left, right
        else:
            right, left = right * kind / 0.16, left * kind / 0.16
        u = np.zeros((100, 128))
        if drive_id == "L":
            u[:] = right
        else:
            u[p["A"]:p["J"]] = right
            u[p["J"]:] = right + left
        return u

    def tilt_drive(fid, drive_id, slope, first, stop):
        u = np.zeros((100, 128))
        u[first:stop] = slope * x
        return u

    if name == "K00":
        return
    if name == "K01":
        _rewrite(run, "V1S001", "Z", set_key("u", lambda u: _with(u, (50, 64), 2e-12)))
    elif name == "K02":
        for d in DRIVES:
            _rewrite(run, "V1S001", d, set_key("j_link", lambda j: -j))
    elif name == "K03":
        _rewrite(run, "V1D001", "L", set_key("n", lambda n: np.r_[n[:50], n[50:] * (1 - 2e-10)]))
    elif name == "K04":
        _rewrite(run, "V1S001", "L", set_key("j_link", lambda j: _put(j, (0, 63), 2e-14)))
    elif name == "K05":
        for d in DRIVES:
            def edit(a, d=d):
                _move(a["n"][0], -1.0)
                if d == "Z":
                    _move(a["n"][50], +1.0)
            _rewrite(run, "V1D001", d, edit)
    elif name == "K06":
        k = params["V1D001"]["A"]
        _rewrite(run, "V1D001", "P", lambda a: _move(a["n"][k], +1.0))
        _rewrite(run, "V1D001", "Z", lambda a: _move(a["n"][k], -1.0))
    elif name == "K07":
        k = params["V1D001"]["A"]
        _rewrite(run, "V1D001", "P", lambda a: _move(a["n"][k + 10], +1.0))
        _rewrite(run, "V1D001", "C", lambda a: _move(a["n"][10], -1.0))
    elif name == "K08":
        _rewrite(run, "V1S001", "Z", set_key("E_kin", lambda e: _with(e, (0,), 1e-3)),
                 update_manifest=False)
    elif name == "K09":
        rng = np.random.default_rng(1)
        np.save(run / "extra.npy", rng.normal(size=128) + 1j * rng.normal(size=128))
    elif name == "K10":
        text = table.read_text(encoding="utf-8").splitlines()
        rows = list(csv.DictReader(text))
        for row in rows:
            if row["id"] == "V1S001":
                row["a_au"] = repr(float(row["a_au"]) + 1e-11)
        with table.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=v2_check.TABLE_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    elif name == "K11":
        _rewrite(run, "V1S001", "P", set_key("j_link", lambda j: -j))
    elif name == "K12":
        p = params["V1S001"]
        u_late = tilt_drive("V1S001", "P", p["slope_ha_per_bohr"], p["A"] + 1, p["J"] + 1)
        _rewrite(run, "V1S001", "P", set_key("u", lambda u: u_late))
    elif name in ("K13", "K14"):
        p = params["V1S001"]
        off = 1 if name == "K13" else -1
        u_prop = tilt_drive("V1S001", "P", p["slope_ha_per_bohr"], p["A"] + off, p["J"] + off)

        def edit(a):
            a["n"], a["j_link"] = _propagated("V1S001", "P", u_prop, a)
        _rewrite(run, "V1S001", "P", edit)
    elif name == "K15":
        _rewrite(run, "V1S001", "C", set_key("n", lambda n: np.r_[n[:50], n[50:] * (1 - 1e-3)]))
    elif name in ("K16", "K17", "K18", "K19", "K20"):
        path = archive_path(run, record, "V1A002", "C")
        if name == "K16":
            data = path.read_bytes()
            path.write_bytes(data[: len(data) // 2])
        elif name == "K17":
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files if k != "E_kin"}
            _save(path, arrays)
        elif name == "K18":
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            arrays["n"][70, 40] = np.nan
            _save(path, arrays)
        elif name == "K19":
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            arrays["n"] = arrays["n"].astype(np.float32)
            _save(path, arrays)
        else:
            path.unlink()
        if name != "K20":
            for entry in record["manifest"]:
                if entry["file"] == path.name:
                    entry["sha256"], entry["n_bytes"] = _sha(path), path.stat().st_size
            (run / "record.json").write_text(json.dumps(record, indent=1) + "\n",
                                             encoding="utf-8")
    elif name in ("K21", "K22", "K23", "K24", "K25"):
        kind = {"K21": "swap", "K22": "swap", "K23": 0.08, "K24": 0.08, "K25": 0.18}[name]
        stored_too = name in ("K22", "K24", "K25")
        for d in ("L", "D"):
            u_prop = swap_or_scale("V1A002", d, kind)

            def edit(a, d=d, u_prop=u_prop):
                a["n"], a["j_link"] = _propagated("V1A002", d, u_prop, a)
                if stored_too:
                    a["u"] = u_prop
            _rewrite(run, "V1A002", d, edit)
    elif name == "K26":
        for d in DRIVES:
            _rewrite(run, "V1S001", d, set_key("j_link", lambda j: np.c_[np.zeros(len(j)),
                                                                       j[:, :-1]]))
    elif name in ("K27", "K28"):
        p = params["V1S001"]
        drives = ("C", "P") if name == "K27" else ("P",)
        for d in drives:
            slope = p["slope_ha_per_bohr"] / (2 if name == "K27" else 1)
            first, stop = (0, 100) if d == "C" else (p["A"], p["J"] if name == "K27" else 100)
            u_prop = tilt_drive("V1S001", d, slope, first, stop)

            def edit(a, d=d, u_prop=u_prop):
                a["n"], a["j_link"] = _propagated("V1S001", d, u_prop, a)
                a["u"] = u_prop
            _rewrite(run, "V1S001", d, edit)
    elif name == "M01":
        def edit(a):
            a["E_kin"] = a["E_kin"] + 1.0
            a["X"] = -a["X"]
        _rewrite(run, "V1S001", "C", edit)
    elif name == "M02":
        rng = np.random.default_rng(2)
        np.save(run / "trajectories" / "V1S001.psi.npy", rng.normal(size=(101, 256)))
        np.savez(run / "extra_state.npz", psi=rng.normal(size=(101, 256)))
    elif name == "M03":
        src = archive_path(run, record, "V1S001", "Z")
        with np.load(src) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["trajectory_id"] = np.array("V1S001.1e.v2h050.Z")
        arrays["system_id"] = np.array("V1S001.1e.v2h050")
        np.savez(run / "trajectories" / "V1S001.1e.v2h050.Z.npz", **arrays)
    elif name == "M05":
        _rewrite(run, "V1S001", "Z", set_key("run_id", lambda r: np.array("v2-h100-999")))
    else:
        raise KeyError(name)


def _with(a: np.ndarray, index: tuple, delta: float) -> np.ndarray:
    a = a.copy()
    a[index] += delta
    return a


def _put(a: np.ndarray, index: tuple, value: float) -> np.ndarray:
    a = a.copy()
    a[index] = value
    return a


def failing_checks(outcome: dict) -> frozenset[str]:
    return frozenset(name for name, ok in outcome["checks"].items() if not ok)


def corrupt(run_dir: Path, out_dir: Path, names: list[str] | None = None) -> dict:
    results = {}
    for name in names or list(EXPECTED):
        root = out_dir / "corrupt" / name
        sub_run, table, reviewer = _subset(run_dir, root, SAMPLE_FAMILIES)
        plant(name, sub_run, table)
        outcome = v2_check.check(sub_run, name, root / "checks", reference=v2.reference,
                                 reviewer_table=reviewer, frozen_table=table)
        failed = failing_checks(outcome)
        guards = {}
        record = load_record(sub_run)
        for fid in SAMPLE_FAMILIES:
            try:
                arc = load_family(sub_run, record, fid)
                g = family_guards(fid, arc)
            except Exception as error:  # a damaged archive is the point of some faults
                guards[fid] = {"error": type(error).__name__}
                continue
            passes = guard_passes(fid, g)
            guards[fid] = {k: g[k] for k, ok in passes.items() if not ok}
        results[name] = {
            "description": DESCRIPTION[name],
            "expected": sorted(EXPECTED[name]), "failed": sorted(failed),
            "as_expected": failed == EXPECTED[name],
            "failed_families": outcome["families"]["failed"],
            "first_reason": outcome["reasons"][:1],
            "my_guards_failing": guards,
        }
        print(f"{name} {'ok  ' if failed == EXPECTED[name] else 'DIFF'} "
              f"failed={sorted(failed)} families={outcome['families']['failed']}", flush=True)
        shutil.rmtree(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "corrupt.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return results


def cli(run_dir: Path, out_dir: Path, official: Path, python: str) -> dict:
    """Real command on a full copy: unmodified control, then K22."""
    copy_root = out_dir / "full"
    if copy_root.exists():
        shutil.rmtree(copy_root)
    copy_run = copy_root / Path(run_dir).name
    shutil.copytree(run_dir, copy_run)
    checks = out_dir / "cli-checks"
    if checks.exists():
        shutil.rmtree(checks)
    worktree = E003.parents[1]

    def command(check_id):
        cmd = [python, "-B", "experiments/E003/v2_check.py", "--run", str(copy_run),
               "--check-id", check_id, "--out-root", str(checks)]
        proc = subprocess.run(cmd, cwd=worktree, capture_output=True, text=True,
                              env={"OPENBLAS_NUM_THREADS": "1", "TQDM_DISABLE": "1",
                                   "PATH": "/usr/bin:/bin"})
        outcome = json.loads((checks / copy_run.name / check_id / "outcome.json").read_text())
        return proc.returncode, proc.stdout.splitlines()[:3], outcome

    code0, head0, control = command("cli-control")
    reference = json.loads(Path(official).read_text())
    same = {key: control[key] == reference[key] for key in reference if key != "check_id"}
    plant("K22", copy_run, copy_root / "unused.csv")  # K22 edits archives only
    code1, head1, k22 = command("cli-k22")
    result = {"control_exit": code0, "control_head": head0, "control_equal_fields": same,
              "k22_exit": code1, "k22_head": head1, "k22_failed": sorted(failing_checks(k22)),
              "k22_failed_families": k22["families"]["failed"]}
    shutil.rmtree(copy_root)
    (out_dir / "cli.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("score", "corrupt", "cli"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--official", type=Path)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args(argv)
    if args.command == "score":
        result = score(args.run, args.out)
        print(summarise(result))
        ext = extremes(result)
        (args.out / "extremes.json").write_text(json.dumps(ext, indent=1) + "\n")
    elif args.command == "corrupt":
        results = corrupt(args.run, args.out, args.only)
        print(sum(r["as_expected"] for r in results.values()), "of", len(results), "as expected")
    else:
        print(json.dumps(cli(args.run, args.out, args.official, sys.executable), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
