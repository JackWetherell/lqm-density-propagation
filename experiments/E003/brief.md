# E003 implementation planning brief for Claude

**Return a written plan to Jack for review.** The proposed experiment concerns joint propagation of the electron density and particle current in a driven, one-dimensional, one-electron system.

After pulling the reviewed documents, read the [proposal](Project-Proposal.pdf), [architecture](vizualisation/LQM-Architecture.pdf), [README](README.md), [project instructions](CLAUDE.md), [state record](STATE.md) and [mailbox instructions](agent_connection/README.md). Identify the checkout, revision, active work and any Dataset v2 files already on Holly. Compare the available records with this specification.

This assignment is limited to inspection and planning. Leave the working tree, datasets, environments, jobs and remote branches unchanged. Wait for Jack's approval before implementation, data generation, training or benchmark evaluation. Do not open reserved test trajectories during planning.

## 1. Scientific objectives

Estimate the evolution of $n$ and $j$ given their history and the scalar potential applied over each interval. The primary endpoint is autonomous propagation from the ground state over 10 a.u. on previously unseen static potentials. Assess density and current separately. A small error averaged over exact input histories cannot establish that a model will propagate autonomously.

The plan should distinguish the primary full-history experiment from subsequent controls on memory and temporal resolution. Specify the primary run, diagnostics and decision criteria first. Estimate costs separately for the controls.

## 2. Reference calculations and data audit

Use Dataset v2. Inspect existing manifests, recorded recipes and numerical evidence before proposing any generation. Identify reusable data, missing checks and incompatible records. Report any difference from the sampling law below and its effect on comparability. Preserve compatible archives.

- Use one electron in the undriven ground state, with zero initial particle current. Use the three-point kinetic operator on the entire closed box, with `stencil=3`. The 128 sites have `x[i] = (i - 63.5) * 0.2` bohr. Impose zero wavefunction at the walls at ±12.9 bohr.
- Use `h = 0.1` a.u., 100 intervals and 101 frames including zero and 10 a.u. Hold the potential constant on each interval, including any solver substeps. In the iDEA adapter retain the unused drive row at index zero and place interval `k` in solver row `k+1` for one solver step per interval.
- Retain `x[128]`, `t[101]`, `v0[128]`, `u[100,128]`, `n[101,128]`, `j_link[101,127]` and the reduced numerical diagnostics. Here `v0` is the **static** potential. The total potential used by the model is `v0 + u[k]`. The archive contains only the 100 physical drive rows.
- Use the signed instantaneous link current `imag(conj(psi[i]) * psi[i+1]) / dx` for a state normalised by `dx * sum(abs(psi)**2) = 1`. Current flows to the right for positive values. Exterior fluxes vanish. Retain raw float64 observables. Exclude clipping, per-frame renormalisation and stored wavefunctions, including temporary files.
- Check density and signed current against an independent spectral propagation of the same Hamiltonian. Include tests for a reversed current, a one-row drive shift, charge loss and an invalid file. Specify numerical tolerances and separate the finite-box sensitivity from the model error.

### Families and sampling

Use the [family table](experiments/E001/v1_families.csv) with SHA-256 `2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d`. The static potential is the sum of negative Gaussians with depths, centres and standard deviations given by the populated `A`, `c` and `w` columns. Use the original family assignments. All five drives from a well belong to the same partition.

| Partition | Wells per class | Families | Trajectories | Transitions |
| --- | ---: | ---: | ---: | ---: |
| Training | 56 | 168 | 840 | 84,000 |
| Validation | 12 | 36 | 180 | 18,000 |
| Test | 12 | 36 | 180 | 18,000 |

The classes are single, symmetric double and asymmetric double wells. Plan mandatory generation and integrity checks separately from model development. Keep the test split sealed after those checks. Fit input transforms and rate scales exclusively on the training split.

For the proposed draw, enumerate families in training, validation and test order, retaining file order within each group. For zero-based ordinal `i` use the following NumPy draw order.

```python
rng = np.random.Generator(np.random.PCG64(20261218 + i))
s = int(rng.choice([-1, 1]))
A = 2 * int(rng.integers(2, 16))
J = 2 * int(rng.integers(20, 41))
```

Let `V = s * 2 * F * x`, with `F` from the table. Define `G(x,c) = 0.16 exp(-(x-c)^2 / (2 * 0.55^2))` in Ha. Centre `G_R` at the rightmost well centre plus 0.5 bohr and `G_L` at the leftmost centre minus 0.5 bohr. For a single well use its centre for both offsets. Record the realised sign, switch indices and physical times by family. The columns `m` and `q` play no role in this draw.

| Drive | `k < A` | `A <= k < J` | `J <= k < 100` |
| --- | --- | --- | --- |
| Z | 0 | 0 | 0 |
| C | V | V | V |
| P | 0 | V | 0 |
| L | G_R | G_R | G_R |
| D | 0 | G_R | G_R + G_L |

The first switch is at `a = A * h` and the second at `b = J * h`. The earliest affected output frame after a switch at index `k` is `k+1`. When refining the temporal grid, retain the physical switch times and recompute indices.

## 3. Model inputs and supervision

The preparation row and the first interval row refer to the same physical time. The preparation contains the undriven state and the static potential. Add a learned 256-component marker to this row only, immediately after the input projection. The marker distinguishes the two rows even when the initial drive vanishes.

The following construction specifies a single trajectory in physical units. It assumes NumPy, the raw arrays described above and the interval length `h`. The rates are calculated in float64 before any conversion for training.

```python
state = np.concatenate((n, j_link), axis=-1)         # (101, 255)
X = np.empty((101, 383), dtype=np.float64)
X[0] = np.concatenate((state[0], v0))
X[1:] = np.concatenate((state[:-1], v0[None, :] + u), axis=-1)
positions = np.r_[0, np.arange(100)]                 # 0, 0, 1, ..., 99
Y = state[1:]                                       # physical next states
rates = np.diff(state, axis=0) / h                  # (100, 255)
```

The feature slices are `0:128` for density, `128:255` for link current and `255:383` for potential. Time order is supplied by rotary positions and the causal mask. Apply the mask by row order, including the diagonal. A query on row `k+1` can use the preparation and interval rows 0 through `k`.

| Component | Proposed specification |
| --- | --- |
| Input | Shared affine projection from 383 to 256 |
| Transformer | Four pre-LayerNorm residual blocks, four attention heads of width 64, rotary positions on queries and keys |
| Feed-forward sublayer | Affine 256 to 1,024, GELU, affine 1,024 to 256 |
| Output | Final LayerNorm, shared affine 256 to 255, split into 128 density rates and 127 current rates |
| Initialisation | Zero the output projection and its bias so the initial prediction copies the incoming state |
| Parameter check | 3,323,647 trainable parameters with affine biases, nine learned LayerNorm gains and offsets, and the preparation marker |

For each field fit one RMS rate scale over all training trajectories, intervals and components, including stationary controls. Denote these two positive constants by `s_n` and `s_j`. The network returns normalised rates `z_n` and `z_j`. For the single training trajectory above, compute the field means separately and reconstruct the two physical fields as follows.

```python
current_n, current_j = state[:-1, :128], state[:-1, 128:]
loss_n = np.mean((z_n - rates[..., :128] / s_n)**2)
loss_j = np.mean((z_j - rates[..., 128:] / s_j)**2)
loss = 0.5 * (loss_n + loss_j)
next_n = current_n + h * s_n * z_n
next_j = current_j + h * s_j * z_j
```

The two means include batch, interval and spatial axes. Exclude the preparation output. During autonomous propagation use the last generated state in place of the training arrays after the first step. The update always uses the incoming physical fields and the unscaled rates. The potential remains prescribed. Propose fixed input scaling that preserves signs, relative amplitudes and zero current. Document how the training scales and input transforms travel with a checkpoint.

## 4. Training and autonomous evaluation

**Training.** All 100 predictions use exact causal histories in one parallel forward pass. The initial experiment uses only the rate objective. Reserve feedback of predicted states for evaluation. Leave out injected noise, rollout losses, conservation penalties and projections of the predicted fields.

Plan AdamW with zero dropout, 24 complete trajectories per batch, 35 updates per epoch and at most 100 epochs (3,500 updates). The input shape is `[24, 101, 383]` and the supervised output shape is `[24, 100, 255]`. Recommend the learning rate, warm-up, decay schedule, precision, gradient controls, seeds and sampling order. Allow for early stopping on autonomous validation. Explain how the schedule fits the available number of updates.

**Rollout.** Initialise a fresh prefix with `X[0]` and `X[1]` only. For `k = 0, ..., 99` take the final prediction from the visible prefix and update both physical fields using the equations above. For `k < 99` append `[next_n, next_j, v0 + u[k+1]]`. Stop after recording the state at time 10. The final call has 101 input rows and reads `u[99]`. No solver state after time zero may enter inference. Use uncached evaluation of the full visible prefix as the reference for any proposed key/value cache.

**Checks required in the plan**

1. Verify all row indices and target slices, both time-zero positions, switch timing, array order, marker placement and exclusion of the preparation target. Ensure the preparation row cannot attend to the first interval.
2. Compare complete and truncated exact-history passes at every prefix. Perturb future densities, currents and potentials independently. Earlier forecasts must remain unchanged. Replace all solver observables after frame zero during rollout and verify identical generated states.
3. Check parameter counts, the initial copy prediction, the first nonzero gradient to the transformer body, loss scaling, and physical reconstruction from exact rates. Demonstrate that a rate error in one field is visible in its own loss component.
4. Include a synthetic case, a small training-only integration test, a runtime and memory estimate on Holly, and a clean reproduction. Distinguish planned tests from measured evidence.

## 5. Statistical and physical evaluation

Specify the validation design before training. The primary result is an autonomous trajectory from rest on an unseen family. Report both relative errors separately for each resolved drive. For `q` equal to density or link current, use the spatial one-norm on its own grid.

$$
R_q = \frac{\sum_{k=1}^K\Vert \widehat q_k-q_k\Vert _1}
{\sum_{k=1}^K\Vert q_k-q_0\Vert _1}.
$$

The exact and frozen trajectories score zero and one respectively when the denominator is resolved. For Z and unresolved denominators report absolute error and drift. Recommend resolution thresholds, a joint rule for selecting a checkpoint, stopping patience, physical tolerances and a policy for non-finite predictions. Show how the rule prevents an improvement in one field from concealing failure in the other. Retain all failed trajectories in the accounting. Resample whole families within well classes for uncertainty intervals.

The evaluation plan should cover the following tests.

- **Local predictions.** Compare both fields with copying, linear extrapolation and quadratic extrapolation on exact histories. Define the treatment of short prefixes. Report the initial response, changes of drive and free motion separately.
- **Response to the field.** At the second switch of P or D, retain the same prefix and state through the switch time. Change only the potential beginning on that interval. Compare pulse removal with continuation, and addition of the second Gaussian with continuation of the first alone. Evaluate the difference between predicted branches against the reference difference after 1, 4 and 8 steps. For matched parameters the counterfactual references may use C and L translated by the waiting time. Verify equality at the branch point. Give both model branches the same actual preceding history.
- **Stability.** Start two continuations from a moving prefix under the same field. Perturb the last state slightly while preserving particle number and monitor their separation. Report this sensitivity separately from the autonomous error from rest.
- **Physical diagnostics.** Record particle number, negative mass, central flux, left population and link feasibility. With centred lattice divergence `D_x` on links and zero wall flux, evaluate `(n[k+1]-n[k])/h + D_x((j[k]+j[k+1])/2)` on model and reference. The endpoint average introduces quadrature error. Use the reference residual at the same step size as a numerical comparison.

## 6. Subsequent studies

Describe these studies as separately costed follow-ups. Jack will decide whether to proceed after the primary result.

- **Memory.** Compare full history with one, two and eight interval rows plus the preparation. Ensure earlier information cannot pass indirectly through hidden rows or cached keys. Include a feed-forward control using only the present state and potential. Keep supervision and evaluation matched.
- **Interpretation.** Propose access to the embedding and the residual stream after each attention and feed-forward sublayer. Measure linear recovery of the next current change on held-out families against raw-input and untrained controls. The instantaneous current is already an input. Separate decoding from causal interventions.
- **Time resolution.** Compare matched models at `h = 0.1, 0.05, 0.025` a.u. with 100, 200 and 400 intervals. Hold the spatial grid, physical duration, drive times and partitions fixed. Compare errors at common physical times. Retraining at each resolution measures the behaviour of the learning procedure. A convergence claim for fixed weights requires a distinct test.

## 7. Requested response

Begin with a one-page summary of the available data, scientific risks, resource estimates and decisions requiring Jack's review. Then set out the proposed work in dependency order. Give each stage an owner, files to create or reuse, commands, acceptance criteria, estimated cost and evidence to retain. Include versioned data and run paths, a proposed `experiments/E003/` layout and the point at which the state record would be updated.

Plan a laboratory report in Markdown and PDF with a first-page statement of the result, numerical evidence, error distributions, representative failures and reproduction instructions. Include the monitoring views for exact-history predictions and autonomous trajectories. End with the first action proposed after approval and return the plan without executing it.
