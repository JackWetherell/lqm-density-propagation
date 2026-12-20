# LQM | Learning the dynamics of electron density and current

How accurately can we propagate electronic observables in unfamiliar potentials, and how much of their history does a model use? We study these questions in one-dimensional systems with numerical reference solutions. We compare autonomous propagation, examine how physical information is represented and distinguish sensitivity to a past input from evidence that a physical description needs memory.

[Project proposal](Project-Proposal.pdf) · [Project workflow](Project-Workflow.pdf) · [State and decisions](STATE.md) · [Handoff for Claude](UPDATE.md)

## Experiment index

Each experiment keeps its proposal and architecture guide alongside its own scientific record. The E001 and E002 PDFs reconstruct the historical designs from the briefs and recorded settings. The E003 and E004 PDFs preserve the original designs.

| Study | Proposal | Architecture guide | Scientific record |
| --- | --- | --- | --- |
| [E001](experiments/E001/) | [Reference trajectories](experiments/E001/E001-Proposal.pdf) | [Solver, observables and storage](experiments/E001/E001-Architecture.pdf) | [Accepted one-electron Dataset v1](experiments/E001/report-v1-1e/report.md) |
| [E002](experiments/E002/) | [Finite density history](experiments/E002/E002-Proposal.pdf) | [Eight-frame patch model](experiments/E002/E002-Architecture.pdf) | [E002b brief](experiments/E002/brief.md) and [provisional figures](experiments/E002/figures-e002b-001) |
| [E003](experiments/E003/) | [Joint propagation](experiments/E003/E003-Proposal.pdf) | [Four-block model](experiments/E003/E003-Architecture.pdf) | [Validation report](experiments/E003/report-e003-001/report.md) and [monitor guide](vizualisation/E003-monitor-guide.pdf) |
| [E004](experiments/E004/) | [Effect of depth](experiments/E004/E004-Proposal.pdf) | [One-block model](experiments/E004/E004-Architecture.pdf) | [Brief](experiments/E004/brief.md) and [sensitivity guide](experiments/E004/E004-monitor-guide.pdf) |
| [E005](experiments/E005/) | [Physical interpretation](experiments/E005/E005-Proposal.pdf) | [Representation and analysis](experiments/E005/E005-Architecture.pdf) | [Brief](experiments/E005/brief.md) and [input PCA atlas](experiments/E005/LQM-Real-Space-PCA.pdf) |
| [E006](experiments/E006/) | [History in electronic dynamics](experiments/E006/E006-Proposal.pdf) | [History interventions](experiments/E006/E006-Architecture.pdf) | [Brief](experiments/E006/brief.md) and [worked examples](experiments/E006/E006-monitor-guide.pdf) |

## Execution order

1. **E004 is next.** The [E004 prompt](experiments/E004/prompt.md) runs the matched one-block comparison and measures spatial and temporal sensitivity. Keep each seed's initial, selected and final checkpoints for E005 and E006.
2. **E005 follows E004 review.** The [E005 prompt](experiments/E005/prompt.md) analyses those frozen models. It tests whether a small set of principal components makes the next changes in density and current easier to estimate after training. It also resolves the signed contributions from past intervals. The atlas is a pre-embedding illustration from the training recipes.
3. **E006a follows E005 review.** The [E006a prompt](experiments/E006/prompt.md) tests how access to earlier intervals affects the frozen predictions. It uses the same principal directions as E005. Reference replay for force labels, the matched training runs in E006b and the two-electron study in E006c have separate budgets and reviews.

E004, E005 and E006 are proposed studies. The [E003 validation study](experiments/E003/report-e003-001/report.md) obtained median relative errors of 0.111 for density and 0.143 for current, pooled over five seeds. A frozen state scores 1. The 36 test families remain sealed.

The original [architecture link](vizualisation/LQM-Architecture.pdf) remains a copy of the E004 guide for compatibility. Use the experiment index above to identify other versions.

## E003 and E004 comparison

| Property | E003 | E004 |
| --- | ---: | ---: |
| Transformer blocks | 4 | 1 |
| Attention heads per block | 4 | 4 |
| Hidden width / feed-forward width | 256 / 1,024 | 256 / 1,024 |
| Trainable parameters | 3,323,647 | 954,367 |
| Peak learning rate for the five compared seeds | 0.001 | 0.001 |
| Updates per seed | 3,500 | 3,500 |

Both models can read every earlier frame. In a single block, attention reads the embedding of each earlier frame directly. Additional blocks allow a frame to carry information gathered from other times. Removing three blocks also reduces model capacity. The comparison fixes width and update count, with no claim of equal compute.

E004 reuses the [Dataset v2 protocol](experiments/E003/v2_protocol.md), [index](experiments/E003/dataset-v2/index.json), [training scales](experiments/E003/dataset-v2/scales.json) and [evaluation thresholds](experiments/E003/review/e3_thresholds.json). The source data and comparator checkpoints remain read-only. New measurements belong under `runs/E004/` and reviewed evidence under `experiments/E004/`.

## Physical system and Dataset v2

One electron evolves in a closed one-dimensional box under a scalar potential. We use Hartree atomic units and a three-point kinetic operator. The 128 interior sites run from −12.7 to 12.7 bohr at a spacing of 0.2 bohr. The wavefunction vanishes at the walls, one spacing beyond each end. The time step is $h=0.1$ a.u.

The existing reference trajectories were calculated with iDEA and checked by independent spectral propagation. We retain the density $n$ at each site and the particle current $j$ between neighbouring sites. Positive current denotes flow towards increasing $x$. The two wall currents vanish. The sign and normalisation follow from the lattice continuity equation.

$$
n_i=|\psi_i|^2,\qquad j_{i+1/2}=\frac{\operatorname{Im}(\psi_i^*\psi_{i+1})}{\Delta x},\qquad
\dot n_i=-\frac{j_{i+1/2}-j_{i-1/2}}{\Delta x}.
$$

The [family table](experiments/E001/v1_families.csv) specifies 80 single wells, 80 symmetric double wells and 80 asymmetric double wells. Each family contributes five trajectories with a common initial state.

| Drive | Perturbation |
| --- | --- |
| Z | No applied field |
| C | A sustained linear potential starting at time zero |
| P | The same linear potential applied during the interval $[a,b)$ |
| L | A sustained local Gaussian perturbation starting at time zero |
| D | The same local perturbation starting at $a$, with a second Gaussian added at $b$ |

| Partition | Static potentials | Trajectories | Supervised transitions at $h=0.1$ |
| --- | ---: | ---: | ---: |
| Training | 168 | 840 | 84,000 |
| Validation | 36 | 180 | 18,000 |
| Test | 36 | 180 | 18,000 |
| Total | 240 | 1,200 | 120,000 |

Each family belongs to a single partition. The 84,000 training positions include correlated prefixes, stationary intervals and repeated portions of paired drives. Statistical comparisons therefore use the family as the sampling unit. Training statistics, plots for model development and checkpoint selection exclude the test families.

## Prediction task

Let $v_k=v^{\mathrm{stat}}+u_k$ be the total potential on $[t_k,t_{k+1})$. Each interval token is a vector of **383 values** in the order $[n_k,j_k,v_k]$, comprising 128 site densities, 127 link currents and 128 site potentials. A separate preparation row identifies the undriven ground state. Its learned marker is added after embedding.

| Row | Contents | Rotary position | Physical target |
| --- | --- | ---: | --- |
| Preparation | $[n_0,0,v^{\mathrm{stat}}]$ | 0 | Excluded from the loss |
| First interval | $[n_0,0,v_0]$ | 0 | $(n_1,j_1)$ |
| Interval $k$ | $[n_k,j_k,v_k]$ | $k$ | $(n_{k+1},j_{k+1})$ |
| Final interval | $[n_{99},j_{99},v_{99}]$ | 99 | $(n_{100},j_{100})$ |

The mask uses row order, including the diagonal. The two initial rows have the same physical time but different visible histories. Spatial coordinates follow from the fixed order of sites and links.

The E004 embedding projects 383 values to 256 features. The single pre-normalised block has four 64-dimensional attention heads, rotary positions on queries and keys, and a GELU feed-forward network of width 1,024. Both sublayers have residual connections. The final LayerNorm and an independent 256 to 255 affine projection produce 128 density rates and 127 current rates. The readout weights and bias start at zero, so the initial forecast copies both fields.

### Training

For each field $q$ in $\{n,j\}$, the target is the interval rate $r_k^q=(q_{k+1}-q_k)/h$ divided by its own training-set RMS scale $s_q$. The model output $z_k^q$ gives the physical forecast

$$
\widehat q_{k+1}=q_k+h\,s_q z_k^q.
$$

The objective gives equal weight to the two mean squared errors, each averaged over its own spatial components. A single forward pass evaluates all 100 supervised rows against exact causal histories. Predicted states enter the history only during autonomous evaluation.

Train from scratch with seeds 42 to 46. Each run uses 24 trajectories per batch, 35 AdamW updates per epoch and 100 epochs. Use the peak rate selected in E003, with 175 warm-up updates followed by cosine decay. Select the earliest epoch achieving the minimum validation median of the worse of each family's two mean driven errors. Epoch zero is excluded.

### Autonomous propagation

Begin with the preparation and first interval rows. Read the last prediction for both fields. Append the predicted density and current together with the next prescribed potential. Repeat until the model has produced 100 states. The last call uses `u[99]`. The rollout receives no further solver observables.

## Evaluation

For a resolved driven trajectory, compute the following error separately for density and current, using the spatial one-norm on the appropriate grid.

$$
R_q=\frac{\sum_{k=1}^{K}\Vert\widehat q_k-q_k\Vert_1}
{\sum_{k=1}^{K}\Vert q_k-q_0\Vert_1}.
$$

An exact trajectory scores zero. A trajectory held at its initial state scores one. Report absolute errors for Z and for each unresolved response. Record particle number, negative density, central current, left population, the continuity residual and any instability. Compare the residual with the solver at the same sampling interval.

Use the E003 paired field changes, perturbation tests, exact-history baselines and autonomous diagnostics. Estimate the difference in median errors, E004 minus E003, with matched families and seeds. Resample whole families within each well class. A negative difference favours the single block. The learning rate was originally chosen on E003 validation.

## Spatial and temporal sensitivity

The [E003 monitor](vizualisation/E003-monitor-guide.pdf) measures how sensitive a forecast is to each input row. E004 keeps the two spatial indices and field labels before summing the squared derivatives. Choose an exact-history forecast at $t_k$ and an earlier input at $t_m$. The six maps resolve the three input fields $b$ into the two output rates $a$.

$$
J^{a\leftarrow b}_{kmpq} =
\frac{\partial z^a_k(x_p)}{\partial \widetilde X^b_m(x_q)},
\quad a\in\{n,j\},\quad b\in\{n,j,v\}.
$$

The signed maps show where a change in a scaled input raises or lowers a predicted rate. The joint map groups squared derivatives by lag $(k-m)h$ and separation $|x_p-x_q|$. Current lives halfway between sites. A density and its neighbouring current therefore have separation 0.1 bohr. Show preparation separately, since it shares time zero with the first interval. Summing the six contributions and all distances at each lag must recover the corresponding entry of the original C matrix.

The monitor measures local sensitivity on solver histories. Establishing how much history improves prediction would require models trained with restricted contexts. These sensitivities alone cannot identify an exchange-correlation memory kernel.

## History and physical interpretation

For each principal component, E005 plots the variations in density, current and potential associated with an increase of one training standard deviation in its score. E006 pairs the present score with the same fields at successively earlier times. An oscillating system can produce a strong pattern even when the score uses only the present density. The [monitor guide](experiments/E006/E006-monitor-guide.pdf) works through this example and a delayed pulse in a double well.

E006a keeps the preparation, present fields and time indices fixed and removes earlier interval rows from attention. We measure the change in the model's prediction and the change in its error against the solver separately. We then restore selected directions of the attention update to test how much of the effect they carry. E006b asks whether a model trained with the same restriction can match the original model in autonomous propagation. E006c proposes repeating that comparison for two-electron singlets with the interaction switched off and on.

## Repository and environment

Jack Wetherell directs the research and approves experiments and merges. Athena is responsible for experimental design and review. Claude Code leads implementation and execution. Consult [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md) and the [coordination instructions](agent_connection/README.md) before starting work. The live mailbox uses the `agent-connection` branch.

The reference environment uses Python 3.11.4 on Linux and iDEA-latest 1.1.0. For a fresh checkout, create a local environment from the repository root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

Keep raw data, local runs and model checkpoints outside version control. Wavefunctions remain in memory and are discarded after reduction to observables.

## Appendix A. Previous experiments

| Experiment | Scope and evidence |
| --- | --- |
| [E000](experiments/E000/report.md) | Calibration of the iDEA adapter against an independent two-electron reference. The maximum density distance on the specified grid was approximately $6.0\times10^{-14}$. |
| [E001](experiments/E001/report-v1-1e/report.md) | A [pilot](experiments/E001/report-r2/report.md) and [box study](experiments/E001/report-box-r2/report.md) preceded [Dataset v1](experiments/E001/v1_protocol.md), comprising 1,680 one-electron trajectories on 408 sites over 32 a.u. |
| [E002](experiments/E002/brief.md) | The static study E002a was deferred. E002b used eight frames of spatial patches to forecast eight induced densities. Both trials stopped after 11 epochs. Their best validation scores were approximately 1.008 and 1.033, with a frozen reference of 1. See the [run record](STATE.md) and [figures](experiments/E002/figures-e002b-001). |
| [E003](experiments/E003/report-e003-001/report.md) | Four-block, joint density and current propagation on Dataset v2. The [original brief](experiments/E003/brief.md), [architecture](experiments/E003/E003-Architecture.pdf), [proposal](experiments/E003/E003-Proposal.pdf) and [monitor guide](vizualisation/E003-monitor-guide.pdf) document this baseline. |

## Appendix B. Reproduction of the E000 reference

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
