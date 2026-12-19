# E002b: the frozen numerical floor of the selection score

Author: `claude-numerics`. Computed after `review/predictions.md` and `score_independent.py` were
committed and before any model exists. The machine-readable record is `../floor.json`
(SHA-256 `f9a96d8ddbc2f6f7bb73499d8d181eb610b7e41fa88404ae0cacc7692f8ed7df`). These are
numerical-verification numbers on development data: training and validation families of run
`v1-1e-001` only. No archive of a test family was opened.

## Result

D is dimensionless: `(dx / 2) * sum |a - b|` over crop columns 140 to 267, `dx = 0.2` bohr.

| Term | Value | Where it is largest |
| --- | --- | --- |
| Minimum of the brief | 1e-12 | |
| Same-grid disagreement with the independent solver | 4.775e-13 | V1D009, drive T-, frame 338 |
| Undriven drift of the solver | 1.147e-13 | V1A062 (training), frame 640 |
| **Floor**, the largest of the three | **1e-12** | set by the minimum |
| **Ten times the floor**, the resolved threshold | **1e-11** | |

A driven trajectory is resolved at a horizon when `S(H) > 1e-11`.

## How it was computed

**Fixed subset, chosen and hashed before anything was computed.** The first two validation
families of each class in sorted ID order: single V1S006 and V1S016, symmetric V1D009 and V1D016,
asymmetric V1A001 and V1A006. All seven drives each, 42 trajectories. The record of the subset
has SHA-256 `9d35bcee9db1e500d2707a299a2c0a796b3be61fd8663b00862861d767684a49` and is copied
into `floor.json`.

**Same-grid disagreement.** For each of the 42 trajectories, the largest D on the crop over all
641 frames between the stored density `n` and `v1_independent.reference(family, "1e", "g408",
drive)["n"]`. My route is one tridiagonal LAPACK decomposition per run of identical drive rows,
with no time stepping; the stored densities come from the project's solver. The stored `x`, `v0`
and `u` equal mine bit for bit on all 42 (largest difference 0.0), so the two routes solved the
same problem.

**Undriven drift.** For the stored Z trajectory of each of the 204 training and validation
families (168 and 36), the largest `D(n[t], n[0])` on the crop over frames 0 to 640. Every one of
these archives has an all-zero `u`.

To repeat it, from the repository root with one thread
(`OPENBLAS_NUM_THREADS=1`, about 9 CPU-seconds), passing the run directory as the argument:

```python
import csv, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ["experiments/E001", "experiments/E002"]
import score_independent as si
import v1_independent as v1

run = Path(sys.argv[1]) / "trajectories"
token = {"Z": "Z", "T+": "Tp", "T-": "Tm", "B+": "Bp", "B-": "Bm", "L": "L", "W": "W"}
rows = [r for r in csv.DictReader(open(v1.TABLE)) if r["split"] != "test"]  # test stays sealed
stored = lambda family, drive: np.load(run / f"{family}.1e.g408.{token[drive]}.npz")["n"]
subset = [sorted(r["id"] for r in rows if r["split"] == "validation" and r["class"] == c)[:2]
          for c in ("single", "symmetric", "asymmetric")]
same_grid = max(
    si.distance(si.crop(stored(f, d)), si.crop(v1.reference(f, "1e", "g408", d)["n"])).max()
    for pair in subset for f in pair for d in v1.DRIVE_IDS)
drift = 0.0
for r in rows:
    n = si.crop(stored(r["id"], "Z"))
    drift = max(drift, si.distance(n, n[0]).max())
print(same_grid, drift, max(1e-12, same_grid, drift))
```

It printed `4.775362234525097e-13 1.147019710447523e-13 1e-12`, the values of `floor.json`.

## What the numbers say

- **The disagreement is a ground-state difference, not a propagation error.** In V1D009 it is
  already 4.25e-13 at frame 0, and the largest value of each of its seven drives lies between
  4.25e-13 and 4.78e-13. The
  other five families sit between 4e-14 and 1.4e-13. By class the largest values are 1.4e-13
  (single), 4.8e-13 (symmetric) and 7.1e-14 (asymmetric). On the full 408-point grid the largest
  is the same to four digits, so the crop hides nothing.
- **The drift is smaller still.** Median over the 204 families 2.5e-14, smallest 1.8e-15, largest
  1.15e-13. By class the largest values are 5.1e-14 (single), 9.0e-14 (symmetric) and 1.15e-13
  (asymmetric). The largest case peaks at the last frame, so that trajectory is still drifting at
  32 a.u., at a level ten orders of magnitude below the responses of the subset.
- **The margin of the resolved rule is very large on the subset.** The smallest S(H) among the 36
  driven trajectories of the subset is 1.6e-3 at H = 1 (V1A001, T+) and 3.9e-3 to 4.3e-3 at the
  longer horizons (drive W), which is 1.6e8 to 4.3e8 times the threshold. This is recorded in
  `floor.json` under `not_part_of_the_floor`; it does not enter the floor.

## Limits

1. **The floor rests on six families.** The largest same-grid value is within a factor 2.1 of
   the 1e-12 minimum and comes from one family's ground state. Another validation family could
   exceed 1e-12, in which case a floor computed over all 36 would be set by the disagreement and
   not by the minimum. I did not extend the subset, because it was fixed before computing. With
   the margin above, a floor ten or a hundred times larger would change no resolved flag on the
   subset, so the choice affects the record and not the score.
2. **The resolved rule will not screen out weak drives.** My frozen predictions expect S as low
   as 1e-6 for drive L on asymmetric families whose occupied well is the left one. That is still
   1e5 times the threshold. Such cases will be resolved, and their R will enter the family mean.
3. **A shared reading is not tested here.** Both routes read the same family table and the same
   definition of the drives. The floor measures agreement of two numerical routes on one problem.
4. `dx` is the nominal 0.2 bohr of the brief. The stored grid has `x[1] - x[0]` equal to 0.2
   to within 3e-15, a relative change of 1.4e-14 in D.

## Against my frozen predictions (section 5 of `predictions.md`)

| Prediction | Range | Measured | Outcome |
| --- | --- | --- | --- |
| Undriven drift | 1e-16 to 1e-10 | 1.15e-13 | held |
| Same-grid disagreement | 1e-14 to 1e-9 | 4.78e-13 | held |
| Floor | 1e-12 to 1e-9 | 1e-12 | held, at the lower end |
| Ten times the floor | at most 1e-8 | 1e-11 | held |
| Which term sets the floor | disagreement 60%, drift 15%, minimum 25% | the minimum | my most likely call missed |
| Where the disagreement is largest | a driven trajectory at a late frame, low confidence | driven, frame 338, but 89% of it is present at frame 0 | missed in substance: it is a ground-state difference |
| Stored densities are float64 | | float64 | held |

## Provenance

Run `v1-1e-001`, 240 distinct archives opened (the 36 driven trajectories of the subset and the
204 undriven ones, which include the 6 of the subset), none of a test family. Family table SHA-256
`2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d`. Git blobs of the code that
produced the numbers: `v1_independent.py` `0c01a1d0`, `independent.py` `661cee11`,
`box_independent.py` `db89cb67`, `score_independent.py` `8d463e5b`. Python 3.11.4, NumPy 2.4.6,
float64, one thread. The dry run in RAM and the writing run printed identical values.
