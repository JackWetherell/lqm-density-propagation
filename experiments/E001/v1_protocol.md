# E001 · Dataset v1 · Sampling law and generation protocol

**Revision 3, 16 December 2026. The protocol under which Dataset v1 is generated, in phases, the one-electron sector first.** Written by Claude Code, lead developer, from Jack's brief of 16 December 2026 for E001c. It follows [brief.md](brief.md), Revision 1, and changes none of its limits. The brief leaves the sampling law, the parameter ranges and the replacement rule open. Section 2 is the law Claude proposed in Revision 0. Jack accepted it on 16 December 2026, after scientific discussion with Athena.

**Revisions.** Revision 0 (SHA-256 `79f52c5fa569226bae98a5ed89d6e9cfb9c47ed5621a05c5489fff072cf243b0`) was the draft for the sample run, and the sample's records carry that hash. Revision 1 changes no number of the law, the table, the splits, the cases or the checks. It records Jack's decision, names the runs of the full generation, and adds the sample, the pre-flight and the start condition (sections 1, 4, 7 and 8). Revision 1 (SHA-256 `b49b3ba0b1e572f5af4b7fcd932d80701b9098ce73af1bd1868bb8adcc8e85d4`) planned both sectors in two shards and was never run. Revision 2 changes no number of the law, the table or the splits. It generates Dataset v1 sector by sector (sections 1 and 4), replaces the whole-family quarantine by a rule per sector (section 2), adds the reviewer's independent route for every one-electron trajectory to the checks (section 5) and seals the test split from exploratory analysis (section 9). Revision 2 was edited once before the run without a new number, to add the reflection of the reversal drive and the sum rule to sections 5 and 6: the text recorded in STATE.md has SHA-256 `2f8cf6de…` and the text the run `v1-1e-001` and its check record is `d290c35a52…`. The reviewer found this. Revision 3 follows the run and the review and changes no trajectory. The measures of section 6 are taken for training and validation families only, as section 9 already required. Every planned one-electron trajectory must be compared with the independent route and must be one the reviewer froze, whatever the hash list in the checkout holds. The stored moments are held to the stored density. A check asked for no sectors takes those the run declares. `check-001` of `v1-1e-001` was made under Revision 2 and stands: section 10 says what it holds that Revision 3 would not.

Hartree atomic units throughout: lengths in bohr, times in a.u., energies in hartree.

## 1. Decisions this rests on

Jack, 15 December 2026:

- Dataset v1 is simulated and stored with walls at ±40.9 bohr, all 408 points at spacing 0.2 bohr, for 32 a.u. at time step 0.05 a.u. (641 samples). It is generated in two processes.
- The L and W validation ([lw_protocol.md](lw_protocol.md), run `lw-001`) did not meet its rule: against a box twice the size, the stored density agrees within D = 10⁻⁴ through 20.45 a.u. under L and 23.30 a.u. under W, and departs by up to 1.0 × 10⁻³ and 1.7 × 10⁻⁴ afterwards. Jack accepts this for this training.
- After inspecting the sample (section 7), Jack merged Revision 0 with the generator in [PR #12](https://github.com/JackWetherell/lqm-density-propagation/pull/12) at `d0ab648` and said the full dataset is ready to be generated. He asked for no change to the law, so sections 2 and 3 stand as drafted.

Jack, 16 December 2026, in the E001c brief, after scientific discussion with Athena:

- Dataset v1 is one dataset generated in phases. The complete one-electron sector is generated first: 240 families × 7 drives = 1,680 trajectories. The two-electron sector is deferred and is not generated now. The first scientific question is whether the transformer learns accurate, stable density propagation without interaction.
- Jack accepts the sampling law of section 2 and the L and W limits above for this training. Everything else stays as in Revision 1: grid, walls, time step, duration, drives, pulse parameters, numerical method, storage contract and acceptance criteria.
- The table [v1_families.csv](v1_families.csv) is kept exactly, with its checksum, IDs, seeds and splits. Generation, pre-flight and validation select sectors explicitly. The two-electron trajectories can be added later without regenerating a valid one-electron trajectory, in the same archive schema, and inherit their family's split. If a two-electron system later fails admission, its one-electron counterpart stays valid and the incomplete pairing is recorded.
- The test split is sealed from exploratory analysis and model development.
- Jack approved the complete one-electron generation. No two-electron generation and no transformer training follow from this protocol.

## 2. The sampling law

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

**No replacement after a solve, and one sector at a time.** A system whose ground state fails the brief's admission stores nothing for its sector and is not replaced. Its family keeps its ID and its split, and the family's other sector stands. The index of section 4 then records the pairing as incomplete. This replaces the whole-family quarantine of section 2 of the brief for Dataset v1, as Jack's brief of 16 December asks.

**Drives.** The seven of section 4 of the brief, unchanged: Z, T+, T−, B+, B−, L and W, with the family's own F, m and q.

## 3. Splits

Section 6 of the brief, applied by `families.assign_splits`: families grouped by static potential up to reflection, sorted IDs, one NumPy `Generator(PCG64(20261214))`, one permutation per class in the order single, symmetric, asymmetric. Per class 56 train, 12 validation, 12 test. The assignment is the last column of the table and is frozen with it, before any trajectory exists.

## 4. Runs

- **Cases.** Each family × seven drives on the box `g408` in each sector: 7 trajectories a family and sector, 1,680 a sector, each stored whole (408 points, 641 samples). A sector's cases are the same whether it is generated alone or with the other. No wavefunction reaches the disk.
- **Sectors.** `--sectors` names the electron sectors a run holds: `1e`, `2e` or both. The run record and the manifest state them, and the checker is given the same list and holds the run to it.
- **Shards.** `--shard I/N` takes every N-th family of the table starting at the I-th. Each shard is a run of its own, with its own directory, record, manifest and check. Two shards hold 120 families each, 40 of every class.
- **Interruption.** A stopped shard continues with `--resume` at the same commit: the archives present are audited, the ground states solved again, and the trajectories not yet stored are generated.
- **Phase 1, the one-electron sector:** one run, `v1-1e-001`, all 240 families, in one process with one thread. A one-electron trajectory takes under a second, so no shards are needed.
- **Phase 2, the two-electron sector, deferred:** its own runs with `--sectors 2e`, in shards, when Jack decides. Nothing of phase 1 is touched or regenerated.
- **The index.** [v1_index.py](v1_index.py) joins the runs of the phases into one list of trajectories with the run and file that hold each, gives each family its frozen split, and states per family which sectors are stored, not admitted or not generated. A family with one sector stored and the other not admitted is listed as an incomplete pairing. A run enters the index only with a current passed check, and a trajectory in two runs is refused.

```
python experiments/E001/v1_preflight.py --out runs/E001/v1-preflight-002 --sectors 1e
python experiments/E001/run.py --stage v1 --run-dir runs/E001/v1-1e-001 --sectors 1e
python experiments/E001/check.py --stage v1 --run-dir runs/E001/v1-1e-001 --sectors 1e
python experiments/E001/v1_index.py --out runs/E001/v1-index-001.json runs/E001/v1-1e-001
```

A stopped run is continued with its own run command and `--resume` added. A partial run takes `--families ID,ID,...`, and a shard `--shard I/N`.

## 5. Mandatory checks

Each has the limit the brief gives it. One failure makes the verdict of the check REVIEW.

| Check | Limit |
| --- | --- |
| Storage audit, and no file that holds or could hold a state | 0 problems, 0 files |
| The run names the family table the check reads | same SHA-256 |
| The run holds the sectors the check was asked for | the same list |
| Admission of the ground state of every family in every sector of the run, as in the brief | as in the brief |
| Particle number and norm of every stored sample | error ≤ 10⁻⁸ |
| Smallest density | ≥ −10⁻¹² bohr⁻¹ |
| Stored X, X2 and N_left against the same sums over the stored density | to 10⁻¹⁰ |
| Stored grid, times, static potential and drive equal the table's recipe | to 10⁻¹² |
| Undriven run of every system: D to its own first sample | ≤ 10⁻⁶ |
| Symmetric families: T+ against reflected T−, and B+ against reflected B− | D ≤ 10⁻⁶ |
| B against its T: same drive before q, different at q, same density through sample q | exactly, D ≤ 10⁻⁶ |
| One electron: D between each stored density and the reviewer's independent route, at every sample, for every case the reviewer froze | ≤ 10⁻⁶ |
| Every planned one-electron trajectory is compared, and is one the reviewer froze | all of them |
| Frozen splits: no family, system, group or file in two splits, no duplicate initial density (D ≤ 10⁻⁶, direct or reflected) | 0 findings |
| One source revision, clean tree | exactly |
| Coverage: every planned trajectory, no other | exactly |

The reviewer's route for the one-electron sector is [v1_independent.py](v1_independent.py), frozen with its predictions before any trajectory of the phase exists. It reads the table itself and shares no code with the generator. The two-electron sector has no independent route for its own trajectories yet.

## 6. Measured, deciding nothing

For every trajectory of a training or validation family: the share of the electrons outside the central 128 points at each sample, and the largest population within 1 bohr of a wall. For every one-electron tilt and reversal of those families: the departure of the first driven step of the first moment from the lattice sum rule, `(X[1] − X[0]) / (∓F dt²/2) = 1 − dx² E_kin[0]`, which the reviewer derived and which needs no reference. For the stored families: the pairs of initial densities from different splits with 10⁻⁶ < D ≤ 10⁻³, for a person to review. How far B moves from its T after the reversal is measured for the same families. None of these is taken for a test family.

## 7. What was done before the generation

- **Sample.** Runs `v1-s01-a` and `v1-s01-b` at `2852df4` under Revision 0: the first two train families of each class, `V1S001, V1S002, V1D001, V1D002, V1A002, V1A004`, as two shards, 84 trajectories. Nothing from validation or test was generated or looked at. Both checks passed. Shard b was killed after nine trajectories and resumed. Outside the committed checker, all 84 were recomputed by the reviewer's independent route from the table: largest D 4.8 × 10⁻¹³. A two-electron trajectory took 68.9 s with the two processes side by side, which projects to about 16.4 hours and 19.8 GiB for the full generation.
- **Pre-flight.** [v1_preflight.py](v1_preflight.py), `v1-preflight-001` at `902bfe7`, in RAM: all 480 ground states of the 240 families pass the brief's admission on the production box. Across the frozen splits, and against the twelve pilot families, no two initial densities are duplicates (D ≤ 10⁻⁶) or inside the review band (D ≤ 10⁻³). The closest pair across splits is at D = 2.8 × 10⁻³.

## 8. What stands as drafted, and what stays open

Jack accepted the sampling law on 16 December 2026. These are the choices it carries, for Athena's review of the evidence:

1. **The ranges** are the pilot's own: the cautious choice. Wider ranges give more varied physics and leave the region where the box and the admission checks were examined.
2. **Independent centres for the asymmetric wells.** The four pilot rows have c₁ = c₂. Here they are drawn separately.
3. **The single well's centre** moves the whole system and adds little new physics, because the walls are far away.
4. **Fixed L and W amplitudes** (0.08 Ha and 4 %), as in the brief.
5. **No replacement** of a system that fails admission, and no loss of its family's other sector. The pre-flight found no failure in either sector.
6. **A new trajectory role, `dataset`,** in the manifest, beside calibration, pilot and resolution.

Open, and not settled by generating: end masks for L and W after about 20 a.u., scoring, and whether T− and B− stay in training. Every trajectory is stored whole, so each can be decided at training without generating again.

## 9. The sealed test split

The 36 test families are generated, stored and checked like the others: storage, admission, conservation, inputs, the exact relations and the independent route cover every trajectory. Nothing else looks at them. Figures, distributions, baselines, diversity measures and any other exploratory analysis use the training and validation families only, and the analysis code refuses a test family. Scaling statistics are fitted on the training families.

## 10. What the first check holds that this revision would not

`check-001` of `v1-1e-001` was made by the checker at `de9818b`, before the reviewer's findings. Its outcome and residual table hold the section 6 measures for the 36 test families too: the share outside the central 128 points, the population at the walls, the sum-rule departure and the separation of B from its T. Its printed summary names a test family as the place of one of them. Nobody used these numbers: the report's figures and statistics come from the analysis and window modules, which open no density of a test family. The files stay local with the run. The check did not hold the stored moments to the density. That was verified afterwards on all 1,680 archives with the Revision 3 function, read only, and is reported with the lab report.
