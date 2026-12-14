---
name: audits-and-manifests
description: How to audit files for forbidden content by allowlist, count files that could hold a state, and split a run manifest from a run record
metadata:
  type: reference
---

# Storage audits and deterministic manifests

2026-12-13, second task. Methods only. The layout and the allowlists themselves are in the experiment's own files.

## Auditing by allowlist

- Judge a file by what it is allowed to be, never by a list of what it must not be. An archive passes when its keys are exactly the expected set, each with the expected dtype, dimensions and shape. A forbidden array then has no name it could travel under, real or complex.
- Classify every file by content first (signature bytes, then "is it text"), and compare that with what its place in the layout promises. A NumPy file under a `.txt` name and a text file under a `.npy` name are both findings.
- Tie every shape to a grid that is stored beside it. An allowlist of names alone lets a square array pass as a density when its axes are absent. Requiring the axis arrays closes that.
- Keep two counts apart: problems (anything off contract) and files that could hold forbidden content (unknown keys, complex, object or structured arrays, members that need pickle, hidden duplicate members, opaque containers out of place, unreadable files). A misnamed file or a NaN is a failed run and not a stored state. Mixing the two makes the headline count useless.
- A scratch directory has no layout, so the screen there is a heuristic: flag complex and object arrays, and real arrays that are square or have more than two dimensions. Say in the docstring what it cannot see. A real one-dimensional array is indistinguishable from a density.
- No audit sees inside a figure or reads meaning into numbers printed in a log. That limit belongs in the report next to the count.
- Report paths relative to the audited root. Problem lists end up in tracked files.
- Symbolic links: report and do not follow.

## Run manifest and run record

- Two files. The manifest holds what is the same for two builds from the same stored files: IDs, recipes, group keys, pairings, file hashes and sizes, code revision, versions, seeds and unseeded routines. The record holds timings, host, command and timestamps.
- "Same inputs give the same hash" means the same stored files, by hash. A fresh solve gives new bytes and a new manifest hash, and is compared numerically instead.
- Derive every column that the ID implies (system, family, sector, variant, drive, file name) and reject a row where a stored column disagrees. A row is then impossible to mislabel by hand.
- Cross-row checks worth having: unique IDs, unique file names, unique file hashes (each file embeds its own ID, so equal bytes mean one file listed twice), every referenced partner present, one group key per family.
- `verify` compares only the hashed folder. Files written after the manifest, and files that differ run to run, belong to the tree audit.
- The dataset manifest described in my definition (split seed, window length, strides, scaling statistics) is a later, separate thing from a run manifest. Do not merge the two.
