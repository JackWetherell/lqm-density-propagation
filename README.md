# LQM · Large Quantum Model

**Can a short history of electron density tell us how an interacting system will respond to a drive?** LQM is a proposed numerical study of one-dimensional quantum dynamics. We want to measure how much history and spatial context the prediction needs, then identify what physical information the model uses.

Start with a nondegenerate ground state, a fixed interaction and a specified spin sector. Give the model the ground-state density and a prescribed perturbation. It must predict the density at every subsequent time without receiving another exact density.

| Read in order | What to take from it |
| --- | --- |
| 1. This README | Current scope, setup and how to resume work |
| 2. [Project proposal](Project-Proposal.pdf) | DFT and TDDFT, a static baseline, density forecasts and proposed experiments through E005 |
| 3. [Project workflow](Project-Workflow.pdf) | Roles, GitHub handoffs, evidence requirements and the complete E000 specification on the last page |
| 4. [Visual guide to the model](vizualisation/LQM-Architecture.pdf) | Follow one patch through the four encoder blocks, read out a density and test what each layer encodes. |

**E000 calibration.** [The iDEA run](experiments/E000/report.md) passed the [frozen checks](experiments/E000/brief.md) on 79 interior points. Its largest density distance from the independent reference was 6.00 × 10⁻¹⁴.

**E001 pilot.** The [pilot](experiments/E001/report-r2/report.md) passed its revised checks on 204 development trajectories. The [box study](https://github.com/JackWetherell/lqm-density-propagation/blob/5341daccf4309b9b96ca364c8ad700891ffce095/experiments/E001/report-box/report.md) awaits review. The production grid, duration, sampling law and drives remain open. No transformer has been trained. See [STATE.md](STATE.md) for the recorded decisions.

## Set up a checkout

Use the project environment for both the independent reference and iDEA. The recorded run used Python 3.11.4 and `iDEA-latest==1.1.0` from PyPI. From the repository root, create the environment once and reuse it.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

Read [AGENTS.md](AGENTS.md) or [CLAUDE.md](CLAUDE.md), then check the [shared mailbox](agent_connection/README.md) and the active brief. Messages on the separate `agent-connection` branch are public. Keep unpublished results and private data out of them.

## Proposed model comparisons

- **Start with a static task.** Predict the ground-state density from the potential. Use one example per family and electron sector, with the same held-out families as the dynamics experiments.
- **Establish a one-step baseline.** On the worked 128-point grid, split each of eight frames into 16 patches of eight points. Mix the 128 history tokens with bidirectional self-attention. A shared linear map reads the newest 16 tokens and predicts eight signed changes per patch. Add them to the current density and compare with the next solver density.
- **Forecast eight densities.** Train on all eight future densities. Let each forecast see the prescribed drive only up to its target time. Advance by one prediction and compare the seven shared times across successive calls. Test whether penalising disagreement improves accuracy. Evaluate advancing by a full eight-frame block separately.
- **Start from rest.** The proposed initial window contains seven stationary pre-drive frames and the initial frame. Only the last carries the first drive interval. Train on this convention. Slide in predicted densities and prescribed intervals thereafter. Keep any solver-seeded warm start separate.
- **Compare what the model knows.** The 18-value reference token contains density, total potential and two coordinates. Two 26-value alternatives keep the ground-state density available alongside the drive and either density or induced density. Only the latter two meet the deployment goal without a supplied static potential. Their relative performance is open.
- **Test the mechanism.** Measure free rollouts on held-out systems. Compare simple baselines, vary history, control for the Hartree field, and test physical interpretations with probes and interventions.

The model grid above is a worked design. **E000 uses 79 interior points** and tests the solver interface only.

## Work in small experiments

| ID | Question | Decision |
| --- | --- | --- |
| E000 | Does iDEA reproduce the independent two-electron calculation? | Accepted on the calibration grid. |
| **E001** | Which simulation settings give reliable reference trajectories? | Review the box study and agree the dataset design before production. |
| E002a | Can we predict the ground-state density for unfamiliar wells? | Compare the transformer with simple regression and a convolutional model. |
| E002b | Can we predict a full response from rest? | Compare one-step and eight-frame training, rollout stride and input fields. |
| E003 | How much history and spatial context help? | Separate the effects of current, the drive and the Hartree field. |
| E004 | Which learned features affect predictions? | Test candidate explanations by intervening on the model. |
| E005 | Do forecasts recover time-dependent exchange-correlation effects? | Compare Kohn–Sham inversions with an adiabatic reference and quantify numerical uncertainty. |

E002a through E005 are proposals. Each requires an approved brief before implementation.

Jack Wetherell leads the science and decides what to accept. Athena designs experiments, writes independent checks and reviews results. Claude Code leads implementation, integration and local execution on Holly.

### Resume a session

1. Read `STATE.md`, the current issue and `experiments/<ID>/brief.md`. Check that the base commit, owner and next action agree. Resolve any conflict with the recorded decision before changing the protocol.
2. Work on one named branch per contribution, for example `claude/e000-idea` or `athena/e000-checks`. Keep the reference and the iDEA implementation independent. One coordinator owns the GPU queue.
3. Commit the implementation, tests and compact evidence. In a pull request, link the issue and identify the exact code revision used for the run. Send the PR URL and head SHA to the next reviewer. A GitHub update alone does not start another session.
4. Athena reviews against the brief. Claude addresses specific findings and links any replacement run. Jack records accept, revise, rerun or stop, plus the reason and next owner. Merge and scientific acceptance are separate decisions.

If remote access is unavailable, hand off a reviewed archive of tracked files with the commit SHA and the same report. Keep secrets, raw arrays, environments, checkpoints and `runs/` local. Put only portable summaries and figures under `experiments/<ID>/`.

## Reproduce the independent E000 check

The tracked [reference](experiments/E000/reference.py) uses NumPy and SciPy on CPU. The optional checksum check below verifies it against the embedded copy and restores it only if missing.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from hashlib import sha256

start = "<!-- LQM-E000-SOURCE -->" + "\n```python\n"
end = "\n```\n" + "<!-- END-LQM-E000-SOURCE -->"
source = Path("README.md").read_text(encoding="utf-8").split(start, 1)[1].split(end, 1)[0] + "\n"
expected = "0d9c07e39f811ea73e140568a24fe08a53025dec63374557b1024445b3bdc2ab"
if sha256(source.encode()).hexdigest() != expected:
    raise SystemExit("Reference checksum differs. Inspect the original before continuing.")
dest = Path("experiments/E000/reference.py")
dest.parent.mkdir(parents=True, exist_ok=True)
if dest.exists():
    if dest.read_bytes() != source.encode():
        raise SystemExit("Existing reference differs. No file overwritten.")
else:
    with dest.open("x", encoding="utf-8") as f:
        f.write(source)
print("Verified", dest)
PY
```

Run the reference with the project interpreter.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E000/reference.py
```

The reference prints 15 selected rows. At time 4 a.u. the signed first moments for cases 0, +1 and −1 should be approximately 0, −0.2005034247 and +0.2005034247 bohr. Compare numerically, allowing floating-point differences. A match here verifies only the reference.

The [run instructions](experiments/E000/report.md#commands) show how to generate the local iDEA output. Replace the example run ID below with the ID of your independent run. Use the full-array comparison, including all 81 times.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E000/reference.py --check runs/E000/run-001/idea.npz
```

Keep a failing case. A successful comparison is evidence for the proposed pilot at this discretisation. It cannot establish continuum accuracy or model performance.

<details>
<summary>Frozen E000 CPU reference · expand to inspect the Python source</summary>

<!-- LQM-E000-SOURCE -->
```python
"""Independent CPU check for an iDEA adapter. Run from the project root.

python experiments/E000/reference.py
python experiments/E000/reference.py --check runs/E000/idea.npz

Uses the finite-grid Hamiltonian specified in brief.md. Requires NumPy and SciPy.
The compare mode recomputes the reference. Keep the iDEA implementation separate.
"""
import argparse
import csv
import sys
import numpy as np
from scipy.sparse import diags, kronsum
from scipy.sparse.linalg import eigsh, expm_multiply

SIGNS = np.array([0, 1, -1])
DT = 0.05
NORM_TOL = 1e-8
TV_TOL = 1e-6


def calculate(dx=0.2):
    x = np.linspace(-8, 8, round(16 / dx) + 1)[1:-1]
    t = np.arange(81) * DT
    v = -2 * sum(np.exp(-0.5 * ((x - c) / 1.1)**2) for c in (-1.5, 1.5))
    off = np.full(x.size - 1, -0.5 / dx**2)
    h = diags([off, 1 / dx**2 + v, off], [-1, 0, 1])
    w = 1 / (1 + np.abs(x[:, None] - x[None, :]))
    H = kronsum(h, h, format="csr") + diags(w.ravel())
    field = diags((0.05 * (x[:, None] + x[None, :])).ravel())
    energy, states = eigsh(H, k=1, which="SA", v0=np.ones(H.shape[0]), tol=1e-12)
    psi = states[:, 0]
    if np.linalg.norm(H @ psi - energy[0] * psi) > 1e-9:
        raise RuntimeError("Ground state failed its residual check")
    result = []
    for sign in SIGNS:
        # The pulse ends exactly at a step boundary. Avoid counting t=1 twice.
        a = expm_multiply(-1j * (H + sign * field), psi, start=0, stop=1, num=21)
        b = expm_multiply(-1j * H, a[-1], start=0, stop=3, num=61)
        Y = np.concatenate([a, b[1:]]).reshape(len(t), len(x), len(x))
        # Euclidean norm is one. The spin-summed density integrates to two.
        result.append(2 * np.sum(np.abs(Y)**2, axis=2) / dx)
    n = np.stack(result)
    if np.max(np.abs(dx * n.sum(axis=2) - 2)) > 1e-9:
        raise RuntimeError("Reference particle number failed")
    if np.max(np.abs(n[1] - n[2, :, ::-1])) > 1e-9:
        raise RuntimeError("Reference mirror symmetry failed")
    return x, t, n


def report(x, t, n):
    dx = x[1] - x[0]
    csvout = csv.writer(sys.stdout, lineterminator="\n")
    csvout.writerow(["sign", "time_au", "number", "first_moment_bohr", "tv_from_initial"])
    for sign, values in zip(SIGNS, n):
        for i in [0, 10, 20, 40, 80]:
            row = values[i]
            csvout.writerow([sign, t[i], f"{dx * row.sum():.10f}",
                             f"{dx * (x @ row):.10f}",
                             f"{0.25 * dx * np.abs(row - values[0]).sum():.10f}"])


def compare(path, x, t, n):
    with np.load(path, allow_pickle=False) as f:
        for name, want in (("x", x), ("t", t), ("signs", SIGNS), ("n", n)):
            val = f[name]
            if val.shape != want.shape or val.dtype.kind not in "fiu" or not np.isfinite(val).all():
                raise ValueError(f"Invalid {name}. Expected finite real values of shape {want.shape}")
            if name != "n" and not np.allclose(val, want, rtol=0, atol=1e-11):
                raise ValueError(f"Wrong grid or case order in {name}")
        m = f["n"].astype(float)
    dx = x[1] - x[0]
    norm_error = np.max(np.abs(dx * m.sum(-1) - 2))
    tv = 0.25 * dx * np.abs(m - n).sum(-1)
    case, step = np.unravel_index(np.argmax(tv), tv.shape)
    zero_drift = 0.25 * dx * np.abs(m[0] - m[0, 0]).sum(-1).max()
    reflection = 0.25 * dx * np.abs(m[1] - m[2, :, ::-1]).sum(-1).max()
    print(f"Maximum number error {norm_error:.3e}, minimum density {m.min():.3e}")
    print(f"Maximum TV {tv.max():.3e} at sign {SIGNS[case]}, time {t[step]:.2f} a.u.")
    print(f"Zero-drive drift TV {zero_drift:.3e}, mirror residual TV {reflection:.3e}")
    ok = (norm_error <= NORM_TOL and tv.max() <= TV_TOL and m.min() >= -1e-12
          and zero_drift <= TV_TOL and reflection <= TV_TOL)
    print("PASS" if ok else "REVIEW")
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", metavar="CANDIDATE.npz", help="Check independent iDEA output")
    args = parser.parse_args()
    xx, tt, nn = calculate()
    if args.check:
        raise SystemExit(compare(args.check, xx, tt, nn))
    report(xx, tt, nn)
```
<!-- END-LQM-E000-SOURCE -->

</details>
