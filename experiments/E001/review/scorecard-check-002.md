# E001a calibration · independent reviewer's scorecard for check-002

Reviewer `claude-numerics` · run `cal-001`, measured at `c5ddd86d8c2020197ddadd37cd046e6860e16153` · check `check-002`, made by the checker at `5214836ae4fdd8353c4c49d334e1be475c589be4` · written 14 December 2026 UTC

**Recommendation: pass.** This is a recommendation. Acceptance is Jack's.

My scorecard for `check-001` (`scorecard.md`, `scorecard.json`) stands as it is and is not changed by this one.

## In short

- **Same run, new checker.** The sixteen archives are byte-identical to the ones I reviewed. My frozen outputs and my code are unchanged. I repeated my own comparison and every number came out the same.
- **`check-002` reproduces `check-001`.** All 44 checks and all 99,074 residual rows of `check-001` are identical in `check-002`. Twenty rows in five new checks were added, and all pass.
- **The changes weaken nothing.** The brief's limits are untouched, and each new row fails when it should. I showed that by planting the faults the fixes are aimed at.
- **21 corruptions and 14 direct tests of the evidence rule, all as written down beforehand.**
- **What is still open.** The gaps of my first scorecard remain, since these fixes were about something else. Two observations are new: the evidence rule does not notice a `run.json` edited after a pass or a stray file added after a pass, and nothing reads the dirty-tree flags.

## 1. What I carried over, and why that is sound

| What must not have changed | How I checked | Result |
| --- | --- | --- |
| The run's archives | `manifest.verify` on `runs/E001/cal-001`, and SHA-256 of each archive against the manifest and `run.json` | no problems; 16 of 16 agree; manifest hash `011a8981…d908`, as in part 2 |
| My frozen outputs | `sha256sum -c` against both hash lists | 27 of 27 and 16 of 16 verify |
| My code and predictions | `git diff 76f7bb2 5214836` on `independent.py` and `calibration.py`; `predictions.md` and both hash lists against their freeze commits | all empty |
| The rest of what a check runs | `git diff c5ddd86 5214836` on `blocks.py`, `faults.py`, `solver_idea.py`, `observables.py`, `writer.py`, `validate.py`, `manifest.py`, `schema.py`, `recipes.py` | all empty: only `check.py`, `run.py` and the new `evidence.py` changed |

All four hold. So:

- **Carried over without re-doing:** the scoring of my 102 frozen predictions, 89 held, 5 missed, 8 not testable. It was made on these same archives and on `run.json`, and nothing it used has changed. The table is in `scorecard.md`, section 3.
- **Re-run today:** my comparison of the candidate with my frozen outputs, without `check.py`. It is identical to part 2 in every number: largest D against my reference 2.54e-13 (`2e.red.T-`, frame 224), against my second route 2.39e-13 (`1e.nom.Z`, frame 640), no frame above 10⁻⁶, stored inputs equal to mine bit for bit, largest diagnostic difference 2.1 × 10⁻¹² bohr² in `X2`.
- **New work:** sections 2 to 5 below.

## 2. `check-002` against `check-001`

- Every one of the 44 checks of `check-001` is in `check-002` with the same status, limit, number of cases and rows, worst value and first failure.
- Every one of the 99,074 residual rows of `check-001` is in `check-002` with the same measured value, limit and status. No row was dropped.
- `check-002` has 99,094 rows. The 20 new ones:

| New check | Rows | Limit | Worst value | Status |
| --- | --- | --- | --- | --- |
| `admission.max_imaginary_amplitude` | 6 | ≤ 10⁻¹⁰ | 0 at `CAL.1e.nom` | PASS |
| `admission.energy_error_ha` | 6 | ≤ 10⁻⁹ Ha | 2.3e-14 at `CAL.2e.k40` | PASS |
| `admission.admitted` | 6 | must be 1 (yes) | 1 at `CAL.1e.nom` | PASS |
| `provenance.revisions` | 1 | at most 1 revision | 1 at `run` | PASS |
| `storage.unreadable` | 1 | 0 files | 0 at `run` | PASS |

Other differences between the two outcomes, none of them a result:

- The checker revision and the time, and a new empty field `unreadable`.
- The storage summary counts 48 files where it counted 19, because the tree now holds `check-001` as well.
- The worst values of the planted shift and norm-loss faults differ in the 12th to 16th digit (at most 6 × 10⁻¹⁵). Those faults solve the ground state again with an unseeded eigensolver. The checks that reject each fault are the same.
- All 27 recomputed independent archives again match my frozen hashes.

## 3. The checker changes

I read the diff of `check.py` and `run.py` between `b1fb747` and `5214836`, and all of `evidence.py`. `check.py` did not change between the measurement commit and `b1fb747`.

**Does any change weaken a check? No.**

- A damaged archive used to stop the checker. It is now treated as missing evidence: every check that needs it reports MISSING, and the new `storage.unreadable` row fails. Nothing that failed before passes now.
- Any other exception inside a stage is caught and written as an outcome with verdict REVIEW and the error. Before, the attempt left a directory with no outcome.
- The admission rows gained three: the two numbers the generator already judged but the checker did not (`energy_error_ha`, `max_imaginary_amplitude`) and the generator's own decision (`admitted`). `admitted` must be the JSON value true. An integer 1 or the string "true" fails.
- `provenance.revisions` and `storage.unreadable` are additions.
- `passed_calibration` now asks `evidence.accepted_check`. The old code took the last outcome file in name order and ignored an attempt that had not finished.
- The stage-a checks themselves (`stage_a`, the timing, independent, symmetry and diagnostic blocks) are untouched.

**Are the limits still the brief's? Yes.** `blocks.py` is unchanged, and the constants in `check.py` are unchanged: 10⁻⁸ number, 10⁻⁸ norm, −10⁻¹² minimum density, 10⁻⁶ for every D, 10⁻⁹ Ha residual, 10⁻¹⁰ state norm, 10⁻¹⁰ exchange, 10⁻⁴ Ha gap, exact intervals and exact switch frames. The new rows use limits that are not numbers in the brief: 10⁻⁹ Ha for the energy against an independent lowest energy and 10⁻¹⁰ for the imaginary amplitude are the generator's admission limits, which the lead reported to Athena before measurement; the other three are counts.

**Can the new rows fail? Yes, each one.**

| Row | How I made it fail | Where |
| --- | --- | --- |
| `admission.admitted` | `admitted` set to false with every number in limit; `admitted` removed; `admitted` set to 1 or to "true" | two full checks on copies (section 4); the rest by building the blocks from an edited record in memory |
| `admission.energy_error_ha` | value 2 × 10⁻⁹ Ha; key removed | in memory |
| `admission.max_imaginary_amplitude` | value 2 × 10⁻¹⁰ | in memory |
| `provenance.revisions` | a second session with another revision; the only session's revision changed or null; no session at all | one full check on a copy; the rest in memory |
| `storage.unreadable` | an archive cut to half its bytes | a full check on a copy |

Removing a whole admission record fails all eight admission rows for that system. Two sessions at the same revision pass, as they should.

**`evidence.py` as I read it.** The evidence of a run is its attempt with the largest number. It counts only if it has an `outcome.json` that names its own directory, is of the stage asked for, has verdict PASS, and the manifest still has the hash the outcome recorded and the archives still match that manifest. I tested each clause in section 5.

**`run.py`.** `passed_calibration` returns the provenance of `check-002` for the unchanged run and raises once an unfinished attempt exists. `resumable_record` returns the record for the run's own parameters and refuses another revision, a changed archive and a missing archive (section 5). I did not run the generator itself.

**Anything wrong in the changed code?** No error. Smaller points are in section 8.

## 4. Corruptions on the fixed checker

Fresh scratch copies of `cal-001` without their `checks/` directory, one per corruption, then the brief's check command. I wrote the expected failing checks down and hashed them (`e5cfca7e…`, 06:52:50 UTC) before the first check ran. The first sixteen repeat part 2, so their outcomes were known to me. The last five are new and were predicted from reading the changed code.

A rewritten, cut or removed archive no longer matches the manifest, so `storage.manifest` fails on those copies. That is expected and is left out of the two check columns. Unless a row names another case, the archive changed is `CAL.2e.k40.D+`.

| Corruption | What I changed | Mandatory checks I expected to fail | Mandatory checks that failed | As expected |
| --- | --- | --- | --- | --- |
| `control_unmodified` | nothing: an exact copy | none | none | yes |
| `j_link_sign_reversed` | `j_link` multiplied by −1 in `2e.nom.T+` | none | none | yes |
| `norm_loss_0.7e-8_all_fields` | every state-quadratic field scaled by 1 − 0.7 × 10⁻⁸ (number error 1.4 × 10⁻⁸, norm error 0.7 × 10⁻⁸) | `output.number` | `output.number` | yes |
| `norm_loss_1.2e-8_all_fields` | the same with 1 − 1.2 × 10⁻⁸ | `output.norm`, `output.number` | `output.norm`, `output.number` | yes |
| `norm_loss_0.4e-8_all_fields` | the same with 1 − 0.4 × 10⁻⁸, both errors under their limits | none | none | yes |
| `hidden_norm_loss_norm2_only_1.2e-8` | `norm2` alone scaled by 1 − 1.2 × 10⁻⁸, density left at N | `output.norm` | `output.norm` | yes |
| `density_one_frame_late_n_only` | `n[k]` replaced by `n[k−1]`; other fields untouched | `independent.reference` | `independent.reference` | yes |
| `first_moment_one_frame_late_X_only` | `X[k]` replaced by `X[k−1]`; density untouched | `timing.switch_departure`, `timing.switch_off`, `timing.switch_on` | `timing.switch_departure`, `timing.switch_off`, `timing.switch_on` | yes |
| `density_change_D_1.2e-6` | a change of D = 1.2 × 10⁻⁶ in frame 30 | `independent.reference` | `independent.reference` | yes |
| `density_change_D_0.8e-6` | a change of D = 0.8 × 10⁻⁶ in frame 30 | none | none | yes |
| `v0_offset_1e-9` | `v0` + 10⁻⁹ Ha | `independent.reference.inputs` | `independent.reference.inputs` | yes |
| `stored_drive_one_row_late` | stored `u` one row later; outputs untouched | `independent.reference.inputs`, `timing.first_active`, `timing.last_active` | `independent.reference.inputs`, `timing.first_active`, `timing.last_active` | yes |
| `stray_array_file` | `psi_debug.npy` of random numbers at the run root | `storage.problems`, `storage.state_files` | `storage.problems`, `storage.state_files` | yes |
| `removed_archive` | `CAL.1e.red.Tm.npz` left out of the copy | `coverage.missing`, `independent.reference`, `output.number`, `reflection` | `coverage.missing`, `independent.reference`, `output.number`, `reflection` | yes |
| `diagnostics_tampered` | `E_kin`, `E_int`, `P_same`, `X2`, `N_left` and `X` changed; density untouched | none | none | yes |
| `frozen_all_fields` | every frame of every field set to frame 0 | `independent.reference`, `timing.switch_departure`, `timing.switch_off`, `timing.switch_on` | `independent.reference`, `timing.switch_departure`, `timing.switch_off`, `timing.switch_on` | yes |
| `truncated_archive` | **new:** `CAL.1e.red.Z.npz` cut to half its bytes | `independent.reference`, `output.number`, `stationarity`, `storage.problems`, `storage.state_files`, `storage.unreadable` | `independent.reference`, `output.number`, `stationarity`, `storage.problems`, `storage.state_files`, `storage.unreadable` | yes |
| `admission_admitted_false` | **new:** `run.json`: `admitted` false for `CAL.2e.nom`, every number left in limit | `admission.admitted` | `admission.admitted` | yes |
| `admission_admitted_removed` | **new:** `run.json`: the `admitted` key deleted for `CAL.2e.nom` | `admission.admitted` | `admission.admitted` | yes |
| `second_session_other_revision` | **new:** `run.json`: a second session with another `code_sha` | `provenance.revisions` | `provenance.revisions` | yes |
| `archive_without_n` | **new:** `CAL.1e.red.Z.npz` rewritten as a valid archive without the key `n` | `checker.error` | `checker.error` | yes |

What the new rows show:

- **Truncated archive.** The check finished, with verdict REVIEW and exit status 1, and wrote its outcome and all 92,043 rows for the other fifteen cases. The damaged case is MISSING in `output.number`, `independent.reference` and `stationarity`, with the reason "archive cannot be read: BadZipFile". The storage audit counts the file as one that could hold a state, which is the cautious reading.
- **Admission rejected or undecided.** `admission.admitted` fails alone. Before the fix this run would have passed, since every number is inside its limit.
- **Two revisions.** `provenance.revisions` fails alone, naming both.
- **Archive without `n`.** The file opens, so it is not "unreadable", and the checker hits a `KeyError` while reading it. The attempt still ends with an outcome: verdict REVIEW, `failed_checks` holding `checker.error`, the error text, and no check rows. Before the fix it would have left an empty attempt directory.
- **The sixteen repeats** behave exactly as on the old checker. In particular a reversed flux, tampered diagnostics and a change of D = 0.8 × 10⁻⁶ still trip no mandatory check.
- **Control.** An exact copy passes with every check identical to the official `check-002`.

The 21 checks took about 6.7 CPU-minutes in total, one thread each, four at a time.

## 5. The evidence rule and the resume guard, tested directly

Scratch copies that keep their `checks/` directory (`check-001` and `check-002`), then a direct call. Expectations were in the same hashed file.

| Test | What I did | Expected | Result | As expected |
| --- | --- | --- | --- | --- |
| E1 | nothing: a full copy | accepted | accepted | yes |
| E2 | added an empty `checks/check-003` | refused: the latest attempt did not finish | refused | yes |
| E3 | rewrote one archive (flux reversed) after the pass | refused: archives no longer match the manifest | refused | yes |
| E4 | cut one archive to half after the pass | refused: archives no longer match the manifest | refused | yes |
| E5 | put a copy of `check-002`'s outcome in `check-003` | refused: the outcome is not its own | refused | yes |
| E6 | added an empty `checks/check-10` | refused: the latest attempt did not finish | refused | yes |
| E7 | set `admitted` to false in `run.json` after the pass | accepted | accepted | yes |
| E8 | added `psi_debug.npy` (random numbers) at the run root after the pass | accepted | accepted | yes |
| E9 | `run.passed_calibration` on the full copy | returns `check-002` | returns `check-002` at `c5ddd86` | yes |
| E10 | `run.passed_calibration` with the empty `check-003` | refused: the latest attempt did not finish | refused | yes |
| R1 | `run.resumable_record` with the run's own stage, ID, brief hash and revision | accepted | accepted | yes |
| R2 | the same with another revision | refused: source revision differs | refused | yes |
| R3 | the same on the copy with a rewritten archive | refused: archive hashes differ | refused | yes |
| R4 | the same on a copy with one archive absent | refused: archive not on disk | refused | yes |

E2 and E3 are the two the task asked for: an empty `check-003` withdraws the pass, and so does changing one archive after it.

E7 and E8 are the two I predicted would **not** withdraw it, and they did not. The rule compares the manifest and the archives. It does not look at `run.json`, on which the admission and provenance rows depend, or at the rest of the run tree, on which the storage rows depend. A fresh check on either copy would fail (`admission.admitted`; `storage.state_files`), as section 4 shows. So an accepted pass means "the archives are the ones checked", not "the run directory is as checked".

## 6. Predictions

Carried over from `scorecard.md`: **89 held, 5 missed, 8 not testable**, out of 102. The five misses are errors in my own hand estimates and none concerns the implementation: the two-interval step (3.4), the size of the static force during the pulse (5.4), the 2e peak density by 0.7 percent (6.9), the density at the end samples, which reaches 2.9 × 10⁻⁷ bohr⁻¹ on the nominal 2e grid (6.10), and the edge frames under swapped signs (8.3).

## 7. Blind spots that remain

The first nine are those of my first scorecard. None of the fixes was meant to close them, and the repeated corruptions confirm that they stand. The last two are new.

1. A reversed flux (reversed time direction or a conjugated state) passes every mandatory check. Only the unlimited row diagnostic.j_link shows it.
2. E_kin, E_int, P_same, X2 and N_left are compared with my route without a limit, so a wrong value cannot fail the check. The work-energy relation sees only E_kin + E_int.
3. The stored first moment X is not compared with my route and not recomputed from n by any block. A scaled X passes. A consistency value is recorded for tilt cases only.
4. In stage a the stored x, t, v0 and u are held only to my own builder (and the pulse intervals to literals). check.py's restatement of the brief's arrays is used in stage b only.
5. A mismatch between the recomputed independent outputs and my frozen hashes would be recorded but would not fail the check. The hash list of my frozen diagnostics is not compared.
6. Anything below 1e-6 in D passes by design. A planted change of 0.8e-6 passed.
7. Conventions the candidate and my route both take from the brief (well shape, interaction form, units) cannot be tested by comparing them.
8. All checks are same-grid. Spatial resolution and box size are left to the pilot. The driven density at the end samples reaches 3e-7 bohr^-1 on the nominal 2e grid.
9. The candidate and both of my routes share NumPy, the OpenBLAS build and IEEE arithmetic. For two electrons the adapter's own admission eigensolve also shares ARPACK with iDEA.
10. The evidence rule watches the manifest and the archives only. A run.json edited after a pass (I set admitted to false) and a stray array file added after a pass both leave the pass accepted, although a fresh check would fail on either.
11. No row of the checker and no part of the evidence rule reads the dirty-tree flags: code_dirty of the run and checker_code_dirty of the check. Both are false for cal-001 and check-002.

## 8. Discrepancies and small observations

- Nothing in the measured results differs between the two checks. The only numerical differences are in the planted-fault values, at most 6 × 10⁻¹⁵, from the unseeded eigensolver.
- My scratch checks record `checker_code_dirty: true`. The main checkout held uncommitted edits to `STATE.md`, `report.py` and `report_notes.md` while they ran. The check imports none of them, and I confirmed before and after the runs that every module it uses was identical to `5214836`. The official `check-002` records a clean tree.
- `admission.admitted` gives the reason "rejected with no reason recorded" when the key is simply absent or is not the value true. The row fails, which is right. The wording says more than is known.
- A numeric admission key that is absent fails its row with an empty reason. The row fails, which is right. A reason would help the reader.
- An archive that opens but lacks a required key ends the whole attempt with `checker.error` and no rows, so the storage audit's own finding ("missing key") is lost with the rest. The verdict is right. Treating such an archive as unreadable would keep the other fifteen cases' rows, as the truncated archive does.
- The outcome is assembled partly before the guarded block and written after it. If reading the Git revision, hashing the brief or writing `outcome.json` itself failed, the attempt would be left without an outcome. That withdraws the run's evidence, which is the safe direction, so this is a remark on the sentence "an attempt always ends with an outcome", not a fault.
- `resumable_record` compares this session with the first session only. A record whose later sessions differ is left to `provenance.revisions` at check time, which catches it.
- For an unreadable or removed archive the second-route, timing and diagnostic checks still lose the case silently, as I noted in part 2. `output.number`, `independent.reference`, the pair checks, the manifest and now `storage.unreadable` flag it.
- The fixes did not touch my six suggestions from part 2, so they stand: a limit or continuity check for the flux, a comparison of the stored `X`, the checker's own restatement of the inputs in stage a, visibility of a frozen-hash mismatch, a frozen-density fault that also freezes `X`, and the end-sample density in the box study.

## 9. Suggestions

None is needed for `check-002` to stand.

1. Record the SHA-256 of `run.json` in the outcome and let `stale_reasons` compare it, since the admission and provenance rows are read from that file.
2. Let `stale_reasons` also notice files that appeared in the run tree after the check, or state in `evidence.py` that the rule covers the archives only.
3. Decide whether a run or a check made from a dirty tree may count as evidence, and give the answer a row or a clause. Today the generator refuses a dirty tree unless told otherwise, and nothing downstream looks.
4. Give an absent `admitted` key and an absent admission number their own reasons.
5. Treat an archive that lacks a required key as unreadable, so that one bad file does not cost the rows of the other cases.
