# E001 · Dataset v1 · Sampling law and generation protocol

**Revision 0, 15 December 2026. A draft for the sample run.** Written by Claude Code, lead developer. It follows [brief.md](brief.md), Revision 1, and changes none of its limits. Section 2 is a proposal: the brief leaves the sampling law, the parameter ranges and the replacement rule open, and they are Jack's and Athena's to accept or change. This revision is used for the sample run only. Dataset v1 itself is generated under the revision Jack accepts after inspecting the sample.

Hartree atomic units throughout: lengths in bohr, times in a.u., energies in hartree.

## 1. Decisions this rests on

Jack, 15 December 2026:

- Dataset v1 is simulated and stored with walls at ±40.9 bohr, all 408 points at spacing 0.2 bohr, for 32 a.u. at time step 0.05 a.u. (641 samples). It is generated in two processes.
- The L and W validation ([lw_protocol.md](lw_protocol.md), run `lw-001`) did not meet its rule: against a box twice the size, the stored density agrees within D = 10⁻⁴ through 20.45 a.u. under L and 23.30 a.u. under W, and departs by up to 1.0 × 10⁻³ and 1.7 × 10⁻⁴ afterwards. Jack accepts this for this training.

## 2. The sampling law (proposed)

**240 families**, 80 in each class: single well, symmetric double well, asymmetric double well. With `g(x, c, w) = exp(−(x − c)² / (2w²))`, a family is a static potential `v₀(x) = −Σᵣ Aᵣ g(x, cᵣ, wᵣ)` and three pulse parameters: the tilt F, the pulse length m and the start q of the second pulse, both in intervals of 0.05 a.u.

Every value is drawn uniformly, and independently of every other, from a closed range on a decimal lattice. The ranges are those the four pilot families of each class span, so the new families stay inside the region the pilot, the box study and the L and W validation examined.

| Class | Wells | Depth A (Ha) | Centre (bohr) | Width w (bohr) |
| --- | --- | --- | --- | --- |
| Single | one, at c | 2.20 to 3.00 | c from −0.60 to 0.60 | 0.95 to 1.50 |
| Symmetric | two equal, at −c and +c | 2.00 to 2.40 | c from 1.50 to 2.10 | 0.95 to 1.20 |
| Asymmetric | left at −c₁, right at +c₂, each drawn on its own | 1.80 to 2.50 | c₁, c₂ from 1.50 to 2.10 | 0.95 to 1.20 |

| Pulse parameter | Range | Lattice step |
| --- | --- | --- |
| Tilt F | 0.020 to 0.050 Ha/bohr | 0.001 |
| Pulse length m | 8 to 40 intervals (0.4 to 2.0 a.u.) | 4 intervals |
| Second pulse start q | 120 to 240 intervals (6 to 12 a.u.) | 4 intervals |

Depths step by 0.01 Ha, centres and widths by 0.01 bohr. Every switch time is a multiple of four intervals, so a model that reads every second or every fourth sample still sees each switch on one of its samples.

**Procedure.** One generator, NumPy `Generator(PCG64(20261215))`, makes every draw. Classes are taken in the order single, symmetric, asymmetric. Within a class, candidates are drawn one after another until 80 are accepted. A candidate takes its numbers in the column order of the table (wells, then F, m, q), each by one call of `Generator.integers` on its lattice with both ends included. A candidate is rejected, and the next drawn, when its static potential is, up to reflection, that of a pilot family or of a family already accepted, or when it is in the asymmetric class and its two wells are mirror images. No candidate was rejected in this draw.

**IDs.** `V1S001` to `V1S080`, `V1D001` to `V1D080`, `V1A001` to `V1A080`, in the order accepted.

**The record** is the table [v1_families.csv](v1_families.csv), SHA-256 `2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d`, written once by [v1_sampling.py](v1_sampling.py). A test redraws it under the installed NumPy (2.4.6) and compares.

**No replacement after a solve.** A family whose ground state fails the brief's admission in either sector is quarantined whole: it keeps its ID and its split and stores nothing. It is reported and not replaced.

**Drives.** The seven of section 4 of the brief, unchanged: Z, T+, T−, B+, B−, L and W, with the family's own F, m and q.

## 3. Splits

Section 6 of the brief, applied by `families.assign_splits`: families grouped by static potential up to reflection, sorted IDs, one NumPy `Generator(PCG64(20261214))`, one permutation per class in the order single, symmetric, asymmetric. Per class 56 train, 12 validation, 12 test. The assignment is the last column of the table and is frozen with it, before any trajectory exists.

## 4. Runs

- **Cases.** Each family × two sectors (one electron, two electrons) × seven drives on the box `g408`: 14 trajectories a family, 3,360 in all, each stored whole (408 points, 641 samples). No wavefunction reaches the disk.
- **Shards.** `--shard I/N` takes every N-th family of the table starting at the I-th. Each shard is a run of its own, with its own directory, record, manifest and check. Two shards hold 120 families each, 40 of every class.
- **Interruption.** A stopped shard continues with `--resume` at the same commit: the archives present are audited, the ground states solved again, and the trajectories not yet stored are generated.
- **Sample run.** The first two train families of each class, `V1S001, V1S002, V1D001, V1D002, V1A002, V1A004`, as two shards: 84 trajectories. Nothing from validation or test is generated or looked at for the sample.

```
python experiments/E001/run.py --stage v1 --run-dir runs/E001/<run-id> [--families ID,ID,...] --shard I/N
python experiments/E001/check.py --stage v1 --run-dir runs/E001/<run-id> [--families ID,ID,...] --shard I/N
```

## 5. Mandatory checks

Each has the limit the brief gives it. One failure makes the verdict of the check REVIEW.

| Check | Limit |
| --- | --- |
| Storage audit, and no file that holds or could hold a state | 0 problems, 0 files |
| The run names the family table the check reads | same SHA-256 |
| Admission of both ground states of every family, as in the brief | as in the brief |
| Particle number and norm of every stored sample | error ≤ 10⁻⁸ |
| Smallest density | ≥ −10⁻¹² bohr⁻¹ |
| Stored grid, times, static potential and drive equal the table's recipe | to 10⁻¹² |
| Undriven run of every system: D to its own first sample | ≤ 10⁻⁶ |
| Symmetric families: T+ against reflected T− | D ≤ 10⁻⁶ |
| B against its T: same drive before q, different at q, same density through sample q | exactly, D ≤ 10⁻⁶ |
| Frozen splits: no family, system, group or file in two splits, no duplicate initial density (D ≤ 10⁻⁶, direct or reflected) | 0 findings |
| One source revision, clean tree | exactly |
| Coverage: every planned trajectory, no other | exactly |

Not checked here: agreement with an independent route. The solver path is the one the calibration, the pilot, the box study and the L and W validation compared with independent routes on this grid. No trajectory of Dataset v1 has its own independent comparison.

## 6. Measured, deciding nothing

For every trajectory: the share of the electrons outside the central 128 points at each sample, and the largest population within 1 bohr of a wall. For the stored families: the pairs of initial densities from different splits with 10⁻⁶ < D ≤ 10⁻³, for a person to review.

## 7. Open for Jack and Athena

1. **The ranges.** The pilot's own ranges are the cautious choice. Wider ranges give more varied physics and leave the region where the box and the admission checks were examined.
2. **Independent centres for the asymmetric wells.** The four pilot rows have c₁ = c₂. Here they are drawn separately.
3. **The single well's centre** moves the whole system and adds little new physics, because the walls are far away.
4. **Fixed L and W amplitudes** (0.08 Ha and 4 %), as in the brief.
5. **No replacement** of a family that fails admission.
6. **A new trajectory role, `dataset`,** in the manifest, beside calibration, pilot and resolution.
