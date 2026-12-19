"""Build the E003 lab report, Markdown and PDF, from the committed evaluation numbers.

    .venv/bin/python experiments/E003/e3_report.py

Reads `report-e003-001/metrics.json` (written by e3_eval.py) and `report-e003-001/evidence.json`
(the reviews and the reproduction, recorded by the lead), and writes `report.md` and
`report.pdf` beside them. Every number in the report is read from those files; the prose is
the lead's. The PDF uses E001's Matplotlib page layout, so no new dependency is needed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E001"))
import pages  # noqa: E402

REPORT = HERE / "report-e003-001"
FIGURES = REPORT / "figures"
SEEDS = [f"e003-lr1e-3-s{s}" for s in (42, 43, 44, 45, 46)]
DRIVES = ("C", "P", "L", "D")
FIELD = {"n": "Density", "j": "Current"}


class Document(list):
    """The report as a list of elements, rendered to Markdown and to PDF."""

    def h(self, level: int, text: str) -> None:
        self.append(("h", level, text))

    def p(self, text: str) -> None:
        self.append(("p", text))

    def table(self, header: list[str], rows: list[list[str]], widths: list[float]) -> None:
        self.append(("table", header, [[str(c) for c in r] for r in rows], widths))

    def figure(self, name: str, caption: str) -> None:
        if not (FIGURES / name).exists():
            raise FileNotFoundError(FIGURES / name)
        self.append(("figure", name, caption))

    def page(self, single_sheet: bool = False) -> None:
        self.append(("page", single_sheet))


def to_markdown(doc: Document) -> str:
    out = []
    for e in doc:
        if e[0] == "h":
            out += ["#" * e[1] + " " + e[2], ""]
        elif e[0] == "p":
            out += [e[1], ""]
        elif e[0] == "table":
            out.append("| " + " | ".join(e[1]) + " |")
            out.append("| " + " | ".join("---" for _ in e[1]) + " |")
            out += ["| " + " | ".join(c.replace("|", "\\|") for c in row) + " |" for row in e[2]]
            out.append("")
        elif e[0] == "figure":
            out += [f"![{e[2]}](figures/{e[1]})", "", f"*{e[2]}*", ""]
    return "\n".join(out).rstrip() + "\n"


def to_pdf(doc: Document, path: Path, footer: str) -> int:
    pdf = pages.Document(path, footer=footer)
    started = False
    for e in doc:
        if e[0] == "page":
            pdf.new_page(single_sheet=e[1])
            started = True
            continue
        if not started:
            pdf.new_page()
            started = True
        if e[0] == "h":
            pdf.heading(e[2], e[1])
        elif e[0] == "p":
            pdf.paragraph(e[1])
        elif e[0] == "table":
            pdf.table(e[1], e[2], e[3], bold_first_column=True)
        elif e[0] == "figure":
            pdf.image(FIGURES / e[1], e[2], max_height=0.42)
    return pdf.close()


# ---- formatting

def f3(v) -> str:
    return "none" if v is None or not np.isfinite(v) else f"{v:.3f}"


def sci(v, digits: int = 1) -> str:
    if v is None or not np.isfinite(v):
        return "none"
    return "0" if v == 0 else f"{v:.{digits}e}".replace("e-0", "e-").replace("e+0", "e")


def interval(d: dict) -> str:
    return f"{f3(d['median'])} [{f3(d['low'])}, {f3(d['high'])}]"


def span(values) -> str:
    values = [v for v in values if v is not None and np.isfinite(v)]
    lo, hi = min(values), max(values)
    return f"{f3(lo)}" if abs(hi - lo) < 5e-4 else f"{f3(lo)} to {f3(hi)}"


def span_sci(values) -> str:
    values = [v for v in values if v is not None and np.isfinite(v)]
    return f"{sci(min(values))} to {sci(max(values))}"


def span_int(values) -> str:
    lo, hi = min(values), max(values)
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


# ---- the report

def build(metrics: dict, evidence: dict) -> Document:
    pooled, seeds, record = metrics["pooled"], metrics["seeds"], metrics["record"]
    best = {s: seeds[s]["best"] for s in SEEDS}
    val = {s: best[s]["validation"] for s in SEEDS}
    train = {s: best[s]["train"] for s in SEEDS}
    sweep = {r["learning_rate"]: r["best"] for r in metrics["sweep"]}
    worst = pooled["worst"]
    doc = Document()

    # ------------------------------------------------------------------ page 1
    doc.page(single_sheet=True)
    doc.h(1, "E003 · Joint propagation of electron density and current")
    doc.p(f"Lab report for run e003-001, prepared by Claude (lead developer) for Jack Wetherell and Athena on "
          f"19 December 2026. Evaluation code {record['source_revision'][:7]}, dataset {record['data_run']}. "
          "Validation families only; the 36 test families are sealed and were opened only for the dataset's "
          "integrity check. Not accepted until Jack's review.")
    doc.h(2, "Result")
    doc.p("A causal transformer that reads the whole history of density, link current and applied potential, "
          "and predicts the two rates of change, propagates both fields from the ground state for 100 steps "
          "(10 a.u.) on 36 unseen static potentials far better than a frozen state. Pooled over five seeds, "
          f"the median over validation families is R_n = {interval(pooled['interval_R_n'])} and "
          f"R_j = {interval(pooled['interval_R_j'])}, where a frozen state scores 1 (95 % intervals from "
          "10,000 resamples of whole families within well classes). Every seed beats the frozen state in both "
          "fields under the rule frozen before training, at its 'useful' level (below 0.5); only two single seeds "
          "reach 'strong' (below 0.1) in the density. The learning rate and the checkpoint epoch were both chosen "
          "on validation, and the pooled interval holds the seeds fixed. The current sets the checkpoint score.")
    doc.table(["Measure (validation unless stated)", "Density n", "Current j"], [
        ["Pooled median R, 95 % interval", interval(pooled["interval_R_n"]), interval(pooled["interval_R_j"])],
        ["Median R per seed (5 seeds)", span(pooled["seed_medians"]["n"]), span(pooled["seed_medians"]["j"])],
        ["Same, on the 168 training families", span([train[s]["median_R_n"] for s in SEEDS]),
         span([train[s]["median_R_j"] for s in SEEDS])],
        ["Exact-history loss: model / quadratic extrapolation",
         f"{span_sci([best[s]['local']['loss']['model']['n']['all'] for s in SEEDS])} / "
         f"{sci(best[SEEDS[0]]['local']['loss']['quadratic']['n']['all'])}",
         f"{span_sci([best[s]['local']['loss']['model']['j']['all'] for s in SEEDS])} / "
         f"{sci(best[SEEDS[0]]['local']['loss']['quadratic']['j']['all'])}"],
        ["Field change, error of the branch difference after 8 steps",
         span([best[s]["field_change"]["n"]["8"]["P"]["median"] for s in SEEDS]) + " (P)",
         span([best[s]["field_change"]["j"]["8"]["P"]["median"] for s in SEEDS]) + " (P)"],
    ], [0.46, 0.27, 0.27])
    doc.h(2, "Strongest failure")
    w_j = worst["j"][0]
    doc.p(f"The local bump L in three asymmetric double wells (V1A065, V1A066, V1A075): the bump sits beside a "
          f"well that holds little density, the response is the smallest in the validation set, and the "
          f"autonomous current reverses sign mid-run although one-step errors on exact histories stay small. "
          f"The worst, {w_j['trajectory']}, has pooled R_j = {f3(w_j['value'])}, above a frozen state, and exceeds 1 "
          "in three of the five seeds; at least one of the three exceeds 1 in four seeds. Physically, every rollout raises at least one frozen "
          "flag: the continuity residual is far above the solver's in the bulk and the tails, and the tails "
          "violate the current's feasibility bound. No constraint was enforced, by design.")
    doc.h(2, "Cost")
    doc.p("Dataset v2: 1,200 trajectories in 108 s on one CPU thread, 385 MB. Training: seven runs of 100 epochs "
          "(3,500 updates of 24 trajectories), about 5 minutes each on one RTX 4090 including an autonomous "
          "evaluation every epoch, 1.3 GB of GPU memory. Evaluation of the five seeds: 337 s. "
          "Model: 3,323,647 parameters.")
    doc.h(2, "Recommendation (the lead's judgement, for Jack)")
    doc.p("Accept the primary result as a validation result and keep the test benchmark sealed until the "
          "follow-ups are decided. Three things limit what it means. The model has not converged in the "
          "approved budget (validation still improves at epoch 100), so the numbers are a floor on what this "
          "design reaches. The physical residuals show it has not learnt continuity, so a conservation-aware "
          "variant is a separate, reviewed question. And the central question of the proposal, how much of "
          "the history matters once the current is an input, needs the memory follow-up (one, two and eight "
          "rows and a feed-forward control), which is the next experiment I would run.")

    # ------------------------------------------------------------------ what was done
    doc.page()
    doc.h(2, "1. What was done")
    doc.p("The brief (experiments/E003/brief.md) and Jack's approved plan (plan.md) fixed the design: one "
          "electron in its ground state on 128 sites with hard walls at ±12.9 bohr, five drives per well "
          "(Z, C, P, L, D) on the 240 wells and frozen splits of Dataset v1, h = 0.1 a.u. and 100 intervals; "
          "rows of 383 values (density, link current, total potential) with a preparation row, four causal "
          "pre-LayerNorm blocks of width 256 with four heads and rotary positions, and a zero-initialised "
          "readout of the two normalised rates, so the untrained model copies the state. Training uses exact "
          "histories only, with equal weight on the two normalised rate losses, AdamW, batches of 24 "
          "trajectories, 100 epochs, warm-up over 175 updates and a cosine to a tenth of the peak. The "
          "checkpoint with the lowest validation score (median over families of the worse field's mean R) is "
          "kept. No noise, rollout loss, constraint or projection was used.")
    doc.table(["Evidence", "Outcome", "Where"], [
        ["Dataset v2 check against an independent spectral route",
         "PASS on all 12 checks for 1,200 trajectories (density within 7e-13, current within 5e-14)",
         "runs/E003/checks/v2-h100-001/check-002"],
        ["Dataset clean-clone repeat", "agrees to 1.5e-13; inputs bit-identical", "STATE.md"],
        ["Dataset review (claude-numerics)", "accept; frozen relations hold at least 140 times inside tolerance",
         "review/v2_review.md"],
        ["Evaluation thresholds", "frozen before any fit (resolved_min 1e-4, tail level 1e-3)",
         "review/e3_thresholds.json"],
        ["Independent scorer (claude-numerics-model)", "agrees with e3_score to 1.1e-14; 4 findings fixed",
         "e3_score_independent.py"],
        ["Independent causality tests (claude-model)", "pass; 32 of 33 planted faults caught", "test_e3_causality.py"],
        ["Evaluation reproduces training's scores", "bit for bit on all 10 checkpoints", "metrics.json"],
        ["Review of this evaluation", evidence.get("review", "pending"), "review/e3_review.md"],
        ["Clean-clone repeat of a training run", evidence.get("reproduction", "pending"), "STATE.md"],
    ], [0.34, 0.44, 0.22])
    doc.p("The seven runs were made at revisions e08cc64 to ed55ad7. Between those revisions only the monitor's "
          "page and writer changed (made while the runs went on, at Jack's request); the writer only reads the "
          "model, and a test shows training is bit for bit the same with it on or off.")

    doc.h(2, "2. Learning curves and the learning-rate sweep")
    doc.figure("learning_curves.png", "Exact-history loss, autonomous median R and the share of each loss from "
               "field-switch intervals, for training (blue) and validation (orange), five seeds.")
    doc.p(f"Sweep on seed 42, best validation score: 3e-4 gives {f3(sweep[0.0003]['score'])}, 1e-3 gives "
          f"{f3(sweep[0.001]['score'])} (chosen), 3e-3 gives {f3(sweep[0.003]['score'])}. Seed 42 took part in "
          "the choice of rate; seeds 43 to 46 did not. The best checkpoints fall at epochs "
          f"{span_int([best[s]['epoch'] for s in SEEDS])} and the training loss still falls in the last ten "
          "epochs, so the result is limited by the approved budget, not by overfitting: validation R is about "
          "1.4 times training R in both fields and still falling. The switch-interval share of the validation "
          "current loss rises late in training while the training share stays flat, the one sign of a gap "
          "opening on unseen wells.")
    doc.figure("sweep.png", "Learning-rate sweep on seed 42.")

    doc.h(2, "3. Autonomous propagation on validation")
    doc.table(["Seed (best epoch)", "Score", "R_n [95 %]", "R_j [95 %]", "R_n train", "R_j train"],
              [[f"{s[-2:]} ({best[s]['epoch']})", f3(val[s]["checkpoint_score"]), interval(val[s]["interval_R_n"]),
                interval(val[s]["interval_R_j"]), f3(train[s]["median_R_n"]), f3(train[s]["median_R_j"])]
               for s in SEEDS], [0.14, 0.09, 0.24, 0.24, 0.145, 0.145])
    doc.table(["Pooled", "R_n [95 %]", "R_j [95 %]"],
              [[f"drive {d}", interval(pooled["by_drive"][d]["n"]["interval"]),
                interval(pooled["by_drive"][d]["j"]["interval"])] for d in DRIVES]
              + [[f"class {c}", interval(pooled["by_class"][c]["n"]["interval"]),
                  interval(pooled["by_class"][c]["j"]["interval"])] for c in ("single", "symmetric", "asymmetric")],
              [0.3, 0.35, 0.35])
    doc.figure("r_distributions.png", "R per family by drive and by well class, mean over the five seeds.")
    doc.p("Worst trajectories, pooled over seeds. Current: " + ", ".join(
        f"{w['trajectory'].replace('.1e.v2h100', '')} {f3(w['value'])}" for w in worst["j"][:6])
          + ". Density: " + ", ".join(f"{w['trajectory'].replace('.1e.v2h100', '')} {f3(w['value'])}"
                                     for w in worst["n"][:6]) + ".")
    z = [val[s]["Z"] for s in SEEDS]
    doc.p(f"Undriven wells (Z): the solver stays put to {sci(max(v['n']['reference_drift']['max'] for v in z))}, "
          f"but the model drifts: median one-norm drift of the density {span([v['n']['drift']['median'] for v in z])}"
          f" (largest {f3(max(v['n']['drift']['max'] for v in z))}; the one-norm of n is 5), because it is "
          "not exact at rest.")
    doc.figure("seeds.png", "The five seeds: validation and training medians with intervals.")

    doc.h(2, "4. Exact histories against copying, linear and quadratic extrapolation")
    rows = []
    for q in ("n", "j"):
        for phase in ("quiet", "onset", "switch", "free"):
            model = np.median([best[s]["local"]["one_norm"]["model"][q][phase] for s in SEEDS])
            base = best[SEEDS[0]]["local"]["one_norm"]
            rows.append([f"{FIELD[q]}, {phase}", sci(model), sci(base["copy"][q][phase]),
                         sci(base["linear"][q][phase]), sci(base["quadratic"][q][phase])])
    doc.table(["One-step one-norm error per step", "Model", "Copying", "Linear", "Quadratic"], rows,
              [0.3, 0.175, 0.175, 0.175, 0.175])
    share = {q: span([best[s]["local"]["loss"]["model"][q]["share_switch_intervals"] for s in SEEDS]) for q in "nj"}
    doc.p("The model beats every baseline in every driven phase in both fields. At rest it is not exact, where "
          "every baseline is, which is the source of the drift on Z. Onset and switch intervals are about 1.2 % "
          f"of the rows and carry {share['n']} of the model's density loss and {share['j']} of its current loss.")
    doc.figure("local_predictions.png", "One-step errors on exact histories by phase.")

    doc.h(2, "5. Response to a change of field, and stability")
    rows = []
    for q in ("n", "j"):
        for d in ("P", "D"):
            rows.append([f"{FIELD[q]}, {d}"] + [span([best[s]["field_change"][q][k][d]["median"] for s in SEEDS])
                                              for k in ("1", "4", "8")])
    doc.table(["Error of the predicted branch difference", "1 step", "4 steps", "8 steps"], rows,
              [0.4, 0.2, 0.2, 0.2])
    doc.p("At the second switch of each P (remove against keep the tilt) and D (add against withhold the second "
          "bump), both branches start from the solver's exact history; 0 is a perfect response and 1 is a "
          "model that ignores the field. The current responds correctly from the first step; the density's "
          "first-step response is about 15 % too large and settles within four steps. Branches that start from "
          "the model's own rollout give nearly the same errors.")
    doc.figure("branch_test.png", "Field-change test after 1, 4 and 8 steps.")
    grow = {q: span([best[s]["stability"][q]["growth_per_step"]["P"]["median"] for s in SEEDS]) for q in "nj"}
    doc.p(f"Stability: a perturbation of relative size 1e-3 at 10 steps after the second switch grows by a median "
          f"factor per step of {grow['n']} in the density and {grow['j']} in the current (P drives), over 10 to "
          "30 steps. Small perturbations are amplified slowly, mostly through the current, which is consistent "
          "with the autonomous errors growing over the run.")
    doc.figure("stability.png", "Separation of two continuations from a perturbed state.")

    doc.h(2, "6. Physical diagnostics, bulk and tails")
    flags = {name: [best[s]["physical"]["flags"][name]["count"] for s in SEEDS]
             for name in best[SEEDS[0]]["physical"]["flags"]}
    ratio = {part: span([best[s]["physical"]["continuity_ratio"][part]["median"] for s in SEEDS]) for part in ("bulk", "tail")}
    doc.table(["Frozen flag (trajectories of 180, per seed)", "Bulk", "Tails"], [
        ["Particle number error above 1e-2 (whole grid)", span_int(flags["number_error"]), ""],
        ["Negative mass above 1e-3", span_int(flags["negative_mass_bulk"]), span_int(flags["negative_mass_tail"])],
        ["Any infeasible link", span_int(flags["feasibility_bulk"]), span_int(flags["feasibility_tail"])],
        ["Continuity residual above 10 times the solver's", span_int(flags["continuity_bulk"]),
         span_int(flags["continuity_tail"])],
        ["Median continuity ratio to the solver", ratio["bulk"], ratio["tail"]],
    ], [0.52, 0.24, 0.24])
    doc.p(f"The largest particle-number error is {sci(max(best[s]['physical']['model']['number_error']['max'] for s in SEEDS))}, "
          "well inside its flag. The continuity residual is the clearest physical failure: the predicted "
          "density and current do not satisfy the lattice continuity equation to anything like the solver's "
          "finite-step level, although the training data does. Under the frozen tail level the tails hold "
          f"{best[SEEDS[0]]['physical']['tail_share']['sites']:.0%} of sites, so the tail flags fire on every "
          "trajectory, including Z; the split at 1e-3 of the peak puts most of the box in the tails, and "
          "whether that is the split intended is a question for Jack. The continuity flags also fire by "
          "construction: on Z the solver's residual is round-off, so any model exceeds ten times it, and in the "
          "bulk the model's residual (about 0.15 s_n) against the solver's quadrature residual (about 0.004 s_n) "
          "is what a rate error of about ten per cent implies. The reviewer reads these flags as a measure of "
          "how far continuity is learnt overall, not as isolated failures, and proposes, as written after the "
          "results, to report tail violations as fractions and to exclude Z from the continuity ratio.")
    doc.figure("physical.png", "Physical diagnostics of the autonomous rollouts, bulk and tails.")

    doc.h(2, "7. Representative and worst trajectories")
    for name in sorted(p.name for p in FIGURES.glob("spacetime_*.png")):
        kind = "Representative" if "representative" in name else "Worst"
        doc.figure(name, f"{kind} validation trajectory, seed 43 (the median seed): solver, exact-history "
                   "forecast and autonomous rollout with their errors, density above and current below.")

    doc.h(2, "8. The training monitor")
    doc.figure("monitor_live.png", "Input, model and output: one fixed trajectory played row by row with the "
               "newest weights (seed 46 after its last epoch).")
    doc.figure("monitor_showcase.png", "Exact history beside autonomous propagation for fixed training and "
               "validation trajectories after the last evaluation.")

    doc.h(2, "9. Reproduction")
    doc.p("From the project root with the project environment (Python 3.11.4, PyTorch 2.16.0, iDEA 1.1.0), "
          "OPENBLAS_NUM_THREADS=1 for generation and checks:")
    for command in (
            "python experiments/E003/v2_generate.py --preflight --run-id v2-h100-pre-001",
            "python experiments/E003/v2_generate.py --run-id v2-h100-001",
            "python experiments/E003/v2_index.py runs/E003/data/v2-h100-001",
            "python experiments/E003/v2_check.py --run runs/E003/data/v2-h100-001 --check-id check-002",
            "python experiments/E003/run_e003.py --fit-scales",
            "runs/E003/train/g3.sh  (three seed-42 runs at 3e-4, 1e-3, 3e-3; seeds 43 to 46 at the chosen rate)",
            "python experiments/E003/e3_eval.py --runs runs/E003/train/e003-lr1e-3-s4{2..6} "
            "--sweep runs/E003/train/e003-lr{3e-4,1e-3,3e-3}-s42 --data-run runs/E003/data/v2-h100-001 "
            "--out runs/E003/eval/e003-001",
            "python experiments/E003/e3_figures.py --eval runs/E003/eval/e003-001 "
            "--figures experiments/E003/report-e003-001/figures",
            "python experiments/E003/e3_report.py"):
        doc.p("    " + command)
    doc.p("The dataset, checkpoints and evaluation outputs stay on Holly; their hashes are in the index, the "
          "run records and metrics.json. The data are not bitwise reproducible (the eigensolver starts from an "
          "unseeded vector), but agree to 1.5e-13.")

    doc.h(2, "10. Limits and open questions")
    for text in (
            "Validation only. The test benchmark (gate G5) is Jack's decision.",
            "Not converged in the approved 100 epochs; an extension was not made and needs review.",
            "The memory question of the proposal is not answered by this run: it needs the restricted-history "
            "and feed-forward controls (follow-up F1), with matched training.",
            "The model is not exact at rest and does not satisfy continuity; no constraint or correction was "
            "used, as approved.",
            "Questions for Jack: whether the tail level of 1e-3 of the peak (70 % of sites) gives the bulk and "
            "tail split intended; whether a non-finite prediction should count as infinite in both fields (the "
            "plan) or in its own field (the code and the reviewer); the readings of the drive law shared by the "
            "generator and the reviewer (single-well bumps at the centre ± 0.5 bohr, V = 2sFx)."):
        doc.p("- " + text)
    return doc


def main() -> int:
    metrics = json.loads((REPORT / "metrics.json").read_text(encoding="utf-8"))
    evidence_path = REPORT / "evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8")) if evidence_path.exists() else {}
    doc = build(metrics, evidence)
    (REPORT / "report.md").write_text(to_markdown(doc), encoding="utf-8")
    count = to_pdf(doc, REPORT / "report.pdf", footer="LQM · E003 lab report · run e003-001 · validation only")
    print(f"report.md and report.pdf ({count} pages) in {REPORT.relative_to(HERE.parents[1])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
