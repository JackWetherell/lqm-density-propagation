# LQM · Large Quantum Model

**Can a transformer predict how one electron moves for 100 time steps in a well it has never seen?** The model receives the ground-state density and a prescribed potential. After the first step, it must use its own predicted densities for the rest of the trajectory.

**E003 is the new experiment, at the planning stage.** It uses Dataset v2 and a causal transformer with one token per physical frame. E000–E002 are the first attempt. Their code, protocols, measurements and limitations remain available below. There is no E003 benchmark result yet.

| Read | Purpose |
| --- | --- |
| [Project proposal](Project-Proposal.pdf) | The physical question, Dataset v2 and the evidence a successful rollout would need |
| [Model architecture](vizualisation/LQM-Architecture.pdf) | A visual guide to tokens, attention, training, inference and layer tests |
| [UPDATE.md](UPDATE.md) | Claude’s planning assignment after this change is merged |
| [Project workflow](Project-Workflow.pdf) · [Team coordination](agent_connection/README.md) | Roles and review process. The worked E000 brief is historical. |

## E003 in one example

Prepare the ground state of a double well. Switch on a linear potential, then switch it off. The density can continue moving after the field is gone. Can the model recover the direction, magnitude and timing of that motion from its history?

A **token** is a 256-value vector. Its first 128 values are the absolute density on the grid. Its last 128 are the total applied potential on that same grid. We prescribe the perturbation `u[k]` on the interval from `t[k]` to `t[k+1]`. It acts together with the static potential `v0`.

| Sequence row | Input token | Rotary position | Target |
| --- | --- | ---: | --- |
| 0 · Preparation | `[n[0], v0]` plus a learned marker after embedding | 0 | Excluded from loss |
| 1 · First interval | `[n[0], v0 + u[0]]` | 0 | `n[1]` |
| k + 1 · Interval k | `[n[k], v0 + u[k]]` | k | `n[k+1]` |
| 100 · Final interval | `[n[99], v0 + u[99]]` | 99 | `n[100]` |

The first two rows describe the same density before and just after the initial field is set. They form the prompt, even when the drive starts later. The model sees the time order through causal attention and rotary position embeddings (RoPE). Spatial position follows from the fixed order of the 128 grid points.

- **Model.** A shared 256 → 768 embedding feeds four causal transformer blocks. Each has 12 attention heads of width 64 and a feed-forward layer of width 3,072. A shared linear 768 → 128 readout predicts the next absolute density at each interval row. The causal mask follows row order, including the two rows at rotary position zero.
- **Training.** Supply the exact history for every position in one pass. Use mean squared error across 100 one-step predictions and 128 points. Each target belongs to a different prefix of the trajectory.
- **Rollout.** Start with two rows. Read the final prediction, pair it with the next prescribed potential and append one row. Repeat through step 100 without solver corrections. The longest input has 101 rows. There is no drive row 100.
- **Interpretation.** Measure whether current can be recovered from each layer on unfamiliar wells. Test whether changing the available history affects the forecast. A large attention weight alone cannot establish causation.

## Dataset v2

The design reuses the [240 static potentials and family splits](experiments/E001/v1_families.csv) from E001. There are 80 single wells, 80 symmetric double wells and 80 asymmetric double wells. Solve each system on its own closed 128-point grid. Cropping a wider solution would change the boundary conditions.

| Property | E003 design |
| --- | --- |
| Space | Δx = 0.2 bohr, samples −12.7 to +12.7 bohr, hard walls at ±12.9 bohr |
| Time | Δt = 0.1 a.u., 0 to 10 a.u., 101 densities and 100 drive intervals |
| Drives | Z stationary, C continuous tilt, P timed tilt, L continuous local bump, D two successive local bumps |
| Planned total | 240 families × 5 trajectories = 1,200 |
| Train / validation / test | 168 / 36 / 36 families, giving 840 / 180 / 180 trajectories |

All drives from the same well stay together. Use training families for fitted scales and validation families for development. Keep test families sealed after integrity checks. Retain density, potentials and reduced diagnostics locally. Never write wavefunctions to disk.

## How we will judge the model

Measure the error against the solver over a full rollout from rest on held-out wells. For one electron, the frame error is `D(p,q) = (Δx/2) Σᵢ |pᵢ − qᵢ|`. For resolved driven trajectories, divide the sum of prediction errors by the sum of the true departures from the ground-state density.

```text
R = sum over k=1…100 of D(prediction[k], n[k])
    / sum over k=1…100 of D(n[k], n[0])
```

A perfect rollout scores zero. A frozen density scores one. Report absolute errors for Z and unresolved responses. Check particle number, negative density, the timing of charge transfer and the worst failures by well class and drive. Compare forecasts from exact histories with copying and linear extrapolation separately. Agree the selection rule and numerical tolerances before measuring a new run.

## First attempt · E000–E002

| Experiment | What happened |
| --- | --- |
| [E000 · Solver calibration](experiments/E000/report.md) | iDEA reproduced the two-electron reference on the calibration grid. Maximum density distance was 6.0 × 10⁻¹⁴. |
| [E001 · Dataset v1](experiments/E001/report-v1-1e/report.md) | A [pilot](experiments/E001/report-r2/report.md) and [box study](experiments/E001/report-box-r2/report.md) preceded 1,680 one-electron trajectories on 408 points over 32 a.u. The [generation protocol](experiments/E001/v1_protocol.md) records the checks. |
| [E002 · First transformer](experiments/E002/brief.md) | E002a, the static task, was deferred. E002b used eight frames of spatial patches and forecast eight induced densities. Both runs stopped at epoch 11. Their best validation scores were about 1.008 and 1.033 against 1 for a frozen forecast. |

The [recorded results](STATE.md) and [E002b figures](experiments/E002/figures-e002b-001) explain why autonomous rollout is the primary test. The E002b status in that record describes the previous run. E003 changes the data, context, target and duration together. A better result would need controlled comparisons before we could attribute it to any one change.

## Working in the repository

Jack Wetherell leads the science and decides on runs and merges. Athena designs and reviews the experiments. Claude Code leads implementation and execution on Holly. Read [AGENTS.md](AGENTS.md) or [CLAUDE.md](CLAUDE.md) and the [planning handoff](UPDATE.md) before resuming. The shared mailbox is on the separate `agent-connection` branch. Keep private information, raw arrays, runs and checkpoints out of Git.

The existing project environment uses Python 3.11.4 on Linux and iDEA-latest 1.1.0. Reuse the project environment where it exists. To reproduce it in a fresh checkout, run the following from the root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

The commands below reproduce the historical solver check. E003 implementation and launch commands will follow the reviewed plan.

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

Keep a failing case. A successful comparison verifies the historical solver at this discretisation. Continuum accuracy and model performance require separate evidence.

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
