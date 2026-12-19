# Dataset v2 protocol

Revision 1, written by Claude (lead developer) from the E003 brief ([brief.md](brief.md), SHA-256 `d7d82702ed8b1011bc1bb15b9efd5fbb72d5408dfed82d68b938b47b680be3df`) and the plan Jack approved on 18 December 2026 ([plan.md](plan.md)). Revision 1 records the reviewer's frozen tolerances in section 6 and the drive table's hash in section 3. The generation (`v2-h100-001`) ran under Revision 0 with the same recipe; no number of the recipe changed between the revisions. Hartree atomic units throughout.

## 1. Purpose

Dataset v2 is the reference data of E003: the density and the link current of one electron, from the ground state of a static potential, under five prescribed drives, on a closed lattice. It is generated once at h = 0.1 a.u. for the primary experiment. The follow-up at h = 0.05 and 0.025 a.u. uses the same recipe with recomputed switch indices and is generated only if Jack approves that follow-up.

## 2. System

- **Lattice.** 128 interior sites, `x[i] = (i - 63.5) * 0.2` bohr, built from a half-integer index so that `x[127 - i] = -x[i]` exactly. Dirichlet walls one spacing beyond the outer sites, at ±12.9 bohr. Three-point kinetic operator, `stencil=3` in iDEA.
- **Families.** The 240 rows of `experiments/E001/v1_families.csv`, SHA-256 `2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d`, with their IDs, classes and splits unchanged: 168 training, 36 validation, 36 test families, 56, 12 and 12 per class. The static potential is `v0 = -Σ_r A_r exp(-(x - c_r)² / (2 w_r²))` over the populated wells. The columns m and q play no role.
- **Initial state.** The ground state of `T + diag(v0)` on the lattice, normalised so that `dx Σ|ψ|² = 1`, admitted by E001's ground-state thresholds (`solver_idea.MAX_RESIDUAL_HA`, `MAX_NORM_ERROR`, `MAX_NEGATIVE_AMPLITUDE`, `MIN_GAP_HA` as a flag) and by zero initial current.
- **Time.** `t[k] = k h`, h = 0.1 a.u., k = 0 … 100. Drive row `u[k]` acts on `[t_k, t_{k+1})`. The adapter leaves iDEA's row 0 unused and puts interval k in solver row k + 1, one exact step per interval (`solver_idea.evolve`).

## 3. Drives

For family ordinal i (families listed in split order train, validation, test, file order within each split):

```python
rng = np.random.Generator(np.random.PCG64(20261218 + i))
s = int(rng.choice([-1, 1]))
A = 2 * int(rng.integers(2, 16))
J = 2 * int(rng.integers(20, 41))
```

With `V = s · 2F · x`, `G(x, c) = 0.16 exp(-(x - c)² / (2 · 0.55²))` Ha, `G_R = G(x, c_right + 0.5)` and `G_L = G(x, c_left - 0.5)` (a single well uses its centre for both):

| Drive | k < A | A ≤ k < J | J ≤ k < 100 |
| --- | --- | --- | --- |
| Z | 0 | 0 | 0 |
| C | V | V | V |
| P | 0 | V | 0 |
| L | G_R | G_R | G_R |
| D | 0 | G_R | G_R + G_L |

The switch times a = 0.1 A and b = 0.1 J a.u. are physical. At a finer step the indices are recomputed from them. The realised table is frozen in `v2_drives.csv` (columns `ordinal,id,class,split,s,A,J,a_au,b_au,slope_ha_per_bohr,c_right_bohr,c_left_bohr`), regenerated bit for bit by `v2_recipes.py --verify` and compared by value with the reviewer's independently drawn table, which agrees on all 240 families. SHA-256 `423bb51a4d13ebb6028ffe49da0873d6dddef506be910db760572b12314ae402`.

## 4. Storage

- One archive per trajectory in E001's schema `lqm-e001-v1`, sector `1e`, variant `v2h100`, trajectory ID `<family>.1e.v2h100.<drive>`, written by E001's `writer`. Fields: `x[128]`, `t[101]`, `v0[128]` (static), `u[100,128]`, `n[101,128]`, `j_link[101,127]`, `norm2`, `X`, `X2`, `N_left`, `E_kin`, `E_int` per frame, all float64.
- `j_link[i] = Im(conj(ψ_i) ψ_{i+1}) / dx`, positive towards larger x, so that `dn_i/dt = -(j_{i+1/2} - j_{i-1/2}) / dx` with zero wall currents.
- No wavefunction, coefficient vector or state is written, including temporary files. No clipping, per-frame renormalisation or rescaling. There is no drive row 100.
- Runs live in `runs/E003/data/<run-id>/` with `record.json` (command, full revision, package versions, thread settings, h, the SHA-256 of the brief, family table and drive table) and a manifest with every archive's SHA-256. The dataset stays on Holly. Only the index (`dataset-v2/index.json`, hashes and metadata) is committed.

## 5. Runs

| Run ID | What | Gate |
| --- | --- | --- |
| `v2-h100-pre-001` | Pre-flight in RAM: all 240 ground states, admission, smallest gap, closest initial densities across splits | G2 |
| `v2-h100-001` | Generation of all 1,200 trajectories | G2 |
| `check-001` of `v2-h100-001` | The check of section 6, written beside the run in `runs/E003/checks/v2-h100-001/check-001/` | G2 |
| `v2-h100-r01` | Clean-clone repeat by `claude-repro`, compared with `v2-h100-001` | G2 |
| `v2-walls-001` | Finite-box sensitivity: walls at ±20.9 and ±40.9 bohr by the spectral route, training and validation families only, numbers only | G2 |

## 6. Checks

Every check is run on all 1,200 trajectories. Test families receive pass or fail only: no descriptive measure, residual, figure or worst case of a test family is kept, printed or reported, and the reader refuses them afterwards. Each check has a planted fault that must make it fail.

| Check | Pass when | Planted fault |
| --- | --- | --- |
| Integrity | Archive present, SHA-256 equals the manifest, loads without pickle, keys, shapes and dtypes of section 4, all finite, ID fields agree with the file name | Truncated or missing archive, extra key, wrong dtype |
| Grid and drive | `x`, `t`, `v0` and `u` equal the reviewer's independent construction | One-row drive shift, swapped G_R and G_L, bump of 0.08 Ha |
| Two routes | `n` and `j_link` agree with the reviewer's spectral route within the frozen tolerances | Reversed current |
| Number | `|dx Σ n_k - 1|` within tolerance at every frame | Charge loss |
| Initial state | Zero initial current within tolerance; the five drives of a family share n_0 | |
| Stationarity | Z drift within tolerance | |
| Timing | P and D equal Z through frame A and first differ at A + 1; C and L differ from Z at frame 1 | One-row shift |
| Delay identities | P for A ≤ k ≤ J equals C delayed by A frames; D for A ≤ k ≤ J equals L delayed | |
| Diagnostics | `norm2`, `X`, `X2`, `N_left` equal their recomputation from `n`; `E_int` is zero; `E_kin` conserves the interval Hamiltonian's energy across each interval and gives the ground-state eigenvalue at frame 0; all within 1e-10 | `E_kin` shifted by 1 Ha, `X` sign-flipped |
| No state on disk | Every array in every archive is real, and the screen of E001's `validate` flags no file | |
| Layout | The run directory holds exactly `record.json`, `log.txt` and the manifest's archives, and every archive carries the run's ID | A stray array, an archive outside the manifest, an archive of another run |
| Recorded, not judged | Trapezoid continuity residual of the reference, `(n_{k+1} - n_k)/h + D_x((j_k + j_{k+1})/2)`, as the level a model is compared with | |

**Tolerances.** Frozen by `claude-numerics` from the equations before any trajectory existed, in [review/v2_predictions.md](review/v2_predictions.md) (SHA-256 `a08b788b2d609859ff5bfc091708599731a55816fd4df04a6f2091ad9f4e1703`). All absolute, float64.

| Quantity | Tolerance |
| --- | --- |
| `x`, `t`, `v0`, `u` against the independent construction | 1e-12 |
| `n` against the reviewer's spectral route, every frame and site | 1e-10 bohr⁻¹ |
| `j_link` against the reviewer's spectral route, every frame and link | 1e-10 a.u. |
| Particle number, `max_k |dx Σ n_k - 1|` | 1e-10 |
| Z drift, `max |n_k - n_0|` | 1e-10 |
| Initial current, and frame 0 common to the five drives | 1e-14 |
| Delay identities on the run's own arrays (A ≤ k ≤ J only) | 1e-10 |
| First frame after a switch must differ from Z in the current by more than | 1e-8 (the lead's, 100 times the current tolerance) |

The reviewer's further guards (first-step and second-switch response ratios, continuity ratio, energy inequalities) are part of its review, not of this check. The diagnostics and layout checks were added after the reviewer's review ([review/v2_review.md](review/v2_review.md), section 5.3) found that the first check (`check-001`) did not read the stored diagnostics, hold the file set, or record its provenance. `check-002` is the first check with them.

**Finite-box sensitivity.** Reported by drive and field as the distance to the wider boxes as a share of the response. The closed box at ±12.9 bohr is the system by design, so this is context for the model error and decides nothing.
