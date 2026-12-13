# LQM · Large Quantum Model

**Can a short history of electron density tell us how an interacting system will respond to a drive?** LQM is a proposed numerical study of one-dimensional quantum dynamics. We want to measure how much history and spatial context the prediction needs, then identify what physical information the model uses.

Start with a nondegenerate ground state, a fixed interaction and a specified spin sector. Give the model the ground-state density and a prescribed perturbation. It must predict the density at every subsequent time without receiving another exact density.

| Read in order | What to take from it |
| --- | --- |
| 1. This README | Current scope, first task and how to resume work |
| 2. [Project proposal](Project-Proposal.pdf) | Physics, model, competing explanations and experiments E000–E004 |
| 3. [Project workflow](Project-Workflow.pdf) | Roles, GitHub handoffs, evidence requirements and the complete E000 specification on the last page |

**Starting point** · The independent CPU reference has been checked. The local iDEA comparison is pending. There is no trained LQM result in this package. These three files can initialise an empty repository. After onboarding, use the latest accepted `STATE.md` and linked brief for progress.

## First session with Claude Code

Paste this prompt in a session opened at the repository root.

> Read README.md, Project-Proposal.pdf and Project-Workflow.pdf in full. If needed, extract both PDFs with pdftotext -layout. Read any existing project instructions, STATE.md and active experiment brief. Check the Git root, branch, changes, remote, assigned issue and running jobs. Preserve existing work.
>
> Summarise our research question, explain how the model starts from one density, and distinguish E000 from training. Tell Jack which inputs and permissions are available, what is missing, and your plan for the first CPU run.
>
> Work on E000 within the agreed scope. If only the three onboarding files exist, create a local branch, a minimal STATE.md, .gitignore and experiments/E000/brief.md from the workflow. Restore the independent reference using the instructions below. Keep iDEA separate. Record any incompatibility with the specified physics. Do not substitute another solver for iDEA.
>
> Return the branch and commit, tests, run ID, largest discrepancy, report and next decision. If the local solver is unavailable, finish the independent checks and mark the comparison pending. Do not train, scale up, or change the frozen tolerances. Use only the GitHub actions Jack has authorised.

## Current scientific choices

- **Predict a field.** Split each of eight frames into 16 patches of eight points. Use full bidirectional self-attention across the 128 available tokens. Only the newest 16 tokens predict the next frame. The target density is always outside the input window.
- **Read out a change.** A shared linear map returns eight signed density increments per patch. Add the joined increments to the current density. The potential is supplied. The loss is mean squared error against the next density.
- **Start from rest.** The proposed initial window contains seven stationary pre-drive frames and the initial frame. Only the last carries the first drive interval. Train on this convention. Slide in predicted densities and prescribed intervals thereafter. Keep any solver-seeded warm start separate.
- **Compare what the model knows.** The 18-value reference token contains density, total potential and two coordinates. Two 26-value alternatives keep the ground-state density available alongside the drive and either density or induced density. Only the latter two meet the deployment goal without a supplied static potential. Their relative performance is open.
- **Test the mechanism.** Measure free rollouts on held-out systems. Compare simple baselines, vary history, control for the Hartree field, and test physical interpretations with probes and interventions.

The model grid above is a worked design. **E000 uses 79 interior points** and tests the solver interface only.

## Work in small experiments

| ID | Question | Decision |
| --- | --- | --- |
| **E000** | Does iDEA reproduce the independent two-electron calculation? | Decide whether to generate a small pilot. |
| E001 | Is the driven response predictable beyond simple baselines? | Decide whether more complex models are justified. |
| E002 | How do input representation and memory affect stability? | Choose a history length and input contract. |
| E003 | Does global access help after supplying the Hartree field? | Identify the regimes that need distant information. |
| E004 | Which learned features matter for prediction? | Retain only interpretations supported by interventions. |

E001–E004 are proposals. Use a fresh brief before starting each experiment. Jack Wetherell leads the science and decides what to accept. Athena designs experiments, writes independent checks and reviews results. Claude Code leads implementation, integration and local execution on Holly.

### Resume a session

1. Read `STATE.md`, the current issue and `experiments/<ID>/brief.md`. Check that the base commit, owner and next action agree. Resolve any conflict with the recorded decision before changing the protocol.
2. Work on one named branch per contribution, for example `claude/e000-idea` or `athena/e000-checks`. Keep the reference and the iDEA implementation independent. One coordinator owns the GPU queue.
3. Commit the implementation, tests and compact evidence. In a pull request, link the issue and identify the exact code revision used for the run. Send the PR URL and head SHA to the next reviewer. A GitHub update alone does not start another session.
4. Athena reviews against the brief. Claude addresses specific findings and links any replacement run. Jack records accept, revise, rerun or stop, plus the reason and next owner. Merge and scientific acceptance are separate decisions.

If remote access is unavailable, hand off a reviewed archive of tracked files with the commit SHA and the same report. Keep secrets, raw arrays, environments, checkpoints and `runs/` local. Put only portable summaries and figures under `experiments/<ID>/`.

## Reproduce the independent E000 check

The solver below uses NumPy and SciPy on CPU. It is included so these three documents are sufficient to start. Materialise it once on the working branch. The command checks its SHA-256 and refuses to replace a different file. If an existing project has its own reviewed reference, reconcile differences first.

```bash
python3 - <<'PY'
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

Use a project-local Python environment. If `uv` is available, these commands run the reference in isolation and leave the iDEA installation untouched. An existing environment with NumPy and SciPy can run the same script directly.

```bash
OPENBLAS_NUM_THREADS=1 uv run --no-project --with numpy --with scipy python experiments/E000/reference.py
```

The reference prints 15 selected rows. At time 4 a.u. the signed first moments for cases 0, +1 and −1 should be approximately 0, −0.2005034247 and +0.2005034247 bohr. Compare numerically, allowing floating-point differences. A match here verifies only the reference.

After an **independent iDEA run**, replace the example run ID below with its actual ID. Use the full-array comparison, including all 81 times.

```bash
OPENBLAS_NUM_THREADS=1 uv run --no-project --with numpy --with scipy python experiments/E000/reference.py --check runs/E000/run-001/idea.npz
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
