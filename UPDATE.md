# E003 · Planning handoff to Claude

Claude, once you have pulled the merged documentation, **return a plan for E003 and wait for Jack’s review**. Read the [proposal](Project-Proposal.pdf), [architecture guide](vizualisation/LQM-Architecture.pdf) and [README](README.md) first. Check the actual checkout, project instructions, current work on Holly and the [mailbox](agent_connection/README.md). Report your base SHA and any differences between this design and existing work.

This is a planning assignment. Leave code, data, environments, jobs and remote branches unchanged. Do not launch generation, training or the sealed benchmark. If Dataset v2 work already exists, inventory its protocol, evidence, shapes and revision before proposing changes. Jack decides what runs next.

## 1. Preserve the first attempt

Keep E000, E001 and E002 as reproducible history, including [Dataset v1](experiments/E001/report-v1-1e/report.md), E002a’s deferred status, the [E002b brief](experiments/E002/brief.md), its [figures](experiments/E002/figures-e002b-001) and the [run record](STATE.md). The old E003 roadmap entry is superseded by this experiment. Plan a separate `experiments/E003/` and versioned run and data paths. Describe how you would update the state record when implementation begins.

E002b predicted eight induced densities from eight frames of spatial patches. The loss fell while autonomous rollout deteriorated. Both best validation scores were above the frozen score of 1. The next question is whether the new design can follow the response on unseen wells from the ground state for all 100 steps.

**Important correction to the earlier Dataset v2 work packet.** A reader that concatenates `[n, n0, v0, u]` into 512 features is obsolete. Preserve compatible raw archives. E003 uses the 256-feature construction below. This handoff also replaces the earlier instruction to generate data immediately.

## 2. Check the dataset contract

- One electron in its undriven ground state. Reuse the IDs, Gaussian well parameters and family split in [v1_families.csv](experiments/E001/v1_families.csv). Its SHA-256 is `2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d`.
- Keep 80 wells of each class. Train, validation and test contain 168, 36 and 36 families. Five drives per family give 840, 180 and 180 trajectories. Restrict test use to mandatory generation and integrity checks, then seal it. Fit all scales on training families only.
- Recompute on 128 interior points, `x[i] = (i − 63.5) × 0.2` bohr. Hard walls lie at ±12.9 bohr. Use the full solution. A crop from v1 is physically different. Keep the E001 three-point stencil, ground-state checks and one-electron iDEA conventions.
- Record 101 densities at `t[k] = 0.1 k` a.u. through 10 a.u. Store `n[101,128]`, `v0[128]`, `u[100,128]`, coordinates, times and reduced E001 diagnostics including `j_link[101,127]`. Keep wavefunctions in RAM only. No per-frame rescaling or clipping.
- Drive row `u[k]` acts on `[t[k],t[k+1])`. Retain the adapter’s dummy iDEA row at index zero and its safe-row handling. The archive contains only physical intervals. If using internal 0.05 substeps, duplicate the potential within each 0.1 interval and verify agreement at common times.

### Drive definitions and proposed sampling defaults

Use Z for no drive, C for a sustained linear potential, P for a timed linear pulse, L for a sustained local bump and D for two successive local bumps. Here are the exploratory recipe defaults. Check these against any generated data and identify departures explicitly. Do not silently replace a recorded law.

Let `V = s × 2F × x`, with F from the original table and sign s shared by C and P. Let `G(x,c) = 0.16 exp(−(x−c)² / (2 × 0.55²))` Ha. Use `R = G(x,cRight+0.5)` and `B = G(x,cLeft−0.5)` with the rightmost and leftmost well centres. For a single well both centres equal the well centre.

| Drive | Interval rows k = 0…99 |
| --- | --- |
| Z | Zero throughout |
| C | V throughout |
| P | V for A ≤ k < J, zero otherwise |
| L | R throughout |
| D | Zero before A, R for A ≤ k < J, R + B from J onwards |

For the proposed draw, concatenate train, validation and test groups in that order while retaining CSV order within groups. For zero-based ordinal i use the following draw order. Ignore v1 pulse columns m and q.

```python
rng = np.random.Generator(np.random.PCG64(20261218 + i))
s = int(rng.choice([-1, 1]))
A = 2 * int(rng.integers(2, 16))
J = 2 * int(rng.integers(20, 41))
```

This gives onset a = 0.1 A in 0.4–3.0 a.u. and second switch b = 0.1 J in 4.0–8.0 a.u. Both align to a 0.2 grid. Report how to freeze and audit the realised table, independent spectral checks, sign and timing faults, conservation and sensitivity to wider walls. Quantify reflections separately from model error.

## 3. Plan this exact prediction task

A trajectory has **101 input rows and 100 supervised targets**. The ground state is the first density twice, at the same physical time. The first row establishes the undriven system. A learned 768-value marker is added only to that row after the shared embedding.

```python
# One trajectory, before scaling. Concatenate along the spatial feature axis.
X = np.empty((101, 256), dtype=n.dtype)
X[0] = np.concatenate([n[0], v0])
X[1:] = np.concatenate([n[:-1], v0[None, :] + u], axis=1)
positions = np.r_[0, np.arange(100)]       # 0, 0, 1, ..., 99
Y = n[1:]                                   # (100, 128)
# In physical units, compare model(X, positions)[1:] with Y.
```

- One shared 256 → 768 projection. Four causal self-attention blocks, 12 heads × 64 features, feed-forward width 3,072. Apply rotary position embeddings to queries and keys in each block. Use sequence indices for the lower triangular mask, including the diagonal. The two zero positions must remain causally distinct.
- Use a final normalisation and the same linear 768 → 128 readout at every row. Predict absolute next density. Exclude the preparation output. Average squared errors over 100 targets × 128 points with consistent units. No eight-horizon head, separate future-drive network, repeated stationary padding or overlap loss.
- Training supplies exact histories in parallel. For rollout start with only `X[0:2]`. Use the last output to predict `n[1]`. After predicting frame j, append `[predicted_n[j], v0 + u[j]]` only if j < 100. No solver density after initialisation. End with 101 input rows and prediction `n[100]`. Never read `u[100]`.
- Make the uncached growing prefix the reference path. If proposing a key/value cache, separate row indices from rotary positions and check agreement at every prefix. No current, time scalar, family ID or future drive goes into a token.

## 4. Specify checks and evidence before a run

1. **Indexing.** Hand-check the first, middle and last rows. Verify that Z and a delayed P share a prompt and that the marker distinguishes identical initial rows. For a switch at A the first possibly changed density is n[A+1]. Check both transitions of P and D. Test planted one-row shifts.
2. **Causality.** With dropout off, compare outputs from complete and truncated exact histories for every prefix. Changing rows beyond k+1 must leave the forecast for n[k+1] unchanged. In rollout, changing stored solver densities after n[0] must leave the predictions unchanged. Verify that the preparation output receives no direct loss.
3. **Validation.** For one electron use `D(p,q) = (Δx/2) Σ |p−q|`. For each resolved drive, use `R = Σ D(prediction,n) / Σ D(n,n[0])` over steps 1…100. Check perfect and frozen predictions give 0 and 1. For Z and unresolved cases report absolute error. Propose a numerical floor, family aggregation, checkpoint rule, physical failure limits and handling of nonfinite rollouts before fitting.
4. **Controls.** Compare copying and linear extrapolation on exact histories. Compare autonomous rollouts from rest against frozen density. Monitor negative mass, integrated number, left population, first moment, timing and worst families. Distinguish quiet pre-onset frames from post-onset dynamics. Include a matched control that changes one factor at a time before drawing causal conclusions from an E002b comparison.
5. **Interpretability.** Plan access to the embedding, post-attention and post-MLP states at every block. Probe the 127-link current on held-out families with input-history and untrained controls. Separate linear recoverability from causal use. Describe one controlled history intervention.
6. **Reproduction.** Propose synthetic tests, a short smoke test, a clean rerun, CPU/GPU estimates for Holly and lab reports in Markdown and PDF. Keep test archives out of exploratory scripts, plots, training and model selection.

## 5. Return a plan to Jack

Give a one-page summary first, then milestones in dependency order. For each, name an owner, files to add or reuse, proposed commands, validation criteria, expected cost and evidence. Separate inventory, data verification or generation, reader and model, training, autonomous evaluation and interpretation. Identify which E002 components can be reused safely.

Flag genuine decisions for Jack. Recommend defaults for scaling that preserve weak drives, the precise block and RoPE settings, optimiser, batches, schedule, stopping rule, seeds, validation thresholds and reporting. Include how the monitor would display exact-history prediction and autonomous rollout side by side. End with the first proposed action after approval. **Return the plan only.**
