---
name: reviewing-a-reader
description: Reviewing code that reads checked evidence and writes a report - what to freeze from the definitions, how to compare number by number and series by series, how to attack its guards in one process when a report is expensive, how to test whether regression tests pin a fix, and where such a layer is usually unguarded
metadata:
  type: reference
---

# Reviewing a reader of checked evidence

Entry of 2026-12-15 (UTC). Methods only. A "reader" is the layer between a checked run and the report: it derives decision numbers (first crossings, lapses, durations, counts) from a residual table and stored arrays, and decides a verdict from conditions on the evidence.

## Freeze, when the task gives the definitions and no values

- Two files. First, by hand: conventions the definitions leave open, exact relations, and a table of what the reader must do at the edges (first excluded sample at 0, at 1, at the last frame, absent; ties between two causes; a cause that makes a later observation invalid). Hash it. Then compute and hash the numbers.
- Write the numbers with `json.dumps(obj, indent=1, sort_keys=True)` plus a newline. The bytes are then reproducible from the parsed object, so a copy inside a tracked review file lets anyone recompute the frozen hash after scratch is gone. Assert the round trip before relying on it.
- Freeze per-system values and bracket values (the series just before and just after each threshold), not only the minima over systems. The brackets show how far a crossing is from a tie, and the per-system values multiply the comparisons.
- A threshold time that is an exact multiple of the sampling step is a tie decided by floating rounding. Compute the sample index in rationals (`fractions.Fraction`), compute what the floating expression gives as a variant, and compute the result with the term one sample late. Then the review can say whether the tie matters, whichever way the implementation rounded.
- A mask "at or beyond a radius" on a grid that has a point at the radius: by index and by comparing positions, both, and say whether they select the same points.

## Comparing

- Classify every comparison: exact integer, exact name, frame index against a reported time, float with a stated cap. Report the count of each kind. A total alone hides that most are easy.
- Values that pass through a fixed-digit table are capped at half its last digit, relative. Values recomputed from arrays by both sides should agree to round-off: report the two classes apart.
- Compare whole series with the stored table, not only the derived indices. Criterion: table rounding (relative) plus a small absolute floor for terms that are differences of sums of order one. A purely relative criterion fails on the tiny early values and a purely absolute one tests nothing late.
- Read from the table the frame at which a step term switches on, and compare with the index from the definition.
- Numbers compared after reading the reader's values are not blind. Count them apart.

## Attacking the guards when one report is expensive

- Time the report command once. If it costs more than a few seconds, call the reader's own functions in one process in the order its build function calls them, with the real stage record and real companions, and a test record taken as passed so that the best verdict is reachable. A guard that stays silent then shows in the verdict.
- Validate that wiring once: one call of the real build function on the true run (stub only the parts that are slow and unrelated) must give the same records as the wiring on the unmodified control.
- For a table: read it once, build each corrupted copy as a new list that shares the untouched row dicts, write it with the same CSV dialect, and delete the copy after reading. First show that the unmodified rewrite is byte-identical to the original, so every hash difference is the planted one.
- For a run directory in which one archive changes: copy the small JSON files, link the big ones, copy only the archive to be altered. Check on a control that the loader follows the links.
- Plant in families, one guard per fault: rows removed (count), counts edited to match (series), a duplicate with the frame number changed (series), a duplicate with the frame number kept (time), a value alone (hash only), a not-a-number (finite check), labels exchanged (nothing).
- For any identity guard (this is another run, this is the accepted prerequisite) plant three levels: the same path through a link or a relative spelling, a renamed copy, and a consistent forgery in which every self-declared field is edited together. The third shows what the identity really rests on.
- For a hand-written record: counts that agree with each other and not with the plan, a success flag beside listed problems, and two records of which one failed.
- Write the expectation of every fault, hash the file, then run. Say in the return that these are predictions from reading.

## Do the regression tests pin the fix?

- A local `git clone --local --no-hardlinks` into scratch gives a tree to mutate without touching the checkout. Run its tests with the main checkout's interpreter.
- Put each original defect back as a small mutation of the new code, not by restoring the old file: tests then fail for the behaviour and not for a missing function.
- Tests without session fixtures run in about a second: one run per mutant. Fixture tests are slow: combine mutants that touch different functions into one run, select the tests by `-k`, and include one test that must still pass as a control of attribution.
- A fix made in prose has no test unless one asserts on sentences. Say so.

## Where a reader is usually unguarded

- A comparison reported in a sentence and not as a condition. Check whether it reaches the verdict and the machine-readable record.
- Records the reader takes on their own word: the check outcome (counts and hashes can be edited with the table), a comparison record (its success flag).
- A cross-check of table against arrays that covers one series family and not the one the decision uses.
- A review record tied to a commit by comparing two commits: uncommitted edits are invisible, and the file list may leave out the text source and helper modules.
- Refusal messages that carry a path as typed, when the report promises to carry none.
- Prose claims in a notes file that are not built from named values.
- Status words that differ between sibling functions in the same empty state.

## A delta review after fixes

- Read the whole diff first, write the expected outcome of every re-run case, hash, then run. Keep the first pass in the record untouched (a `first_pass` key, and the first-pass text left as written under a relabelled heading), and build the updated files from saved copies of the first-pass files so the script can be run again.
- Make the report once at the new commit and `diff` it against the report of the first pass with the timestamp masked. Every changed sentence is then in view, and an unannounced change cannot hide.
- A content hash added in front of structural guards shadows them: any edit of the file now trips the hash first. I predicted "caught by the count" and "caught by the series guard" for two regression cases and was wrong about which guard fired and about the verdict word. Predict the first guard on the path, and test the structural guards on an input that has no hash.
- When a fix keys a guard on an identity (this is the run the hash was committed for), find which file the identity field is read from and edit that field. If the file is not bound to anything, the guard is released by one more edit. Then check what else notices the edit, and edit that too.
- Read the failure-path sentences. Generate one report of a refused input with the slow parts stubbed (figures, PDF, dataset pages) and read the paragraphs that a passing report never prints. A sentence built for the passing case can state the opposite in the failing one.
- A review record can be an input of the thing reviewed: here its summary is printed in the report and read by the report's tests. After writing the record, run the tests that render the report, and keep phrases the tests forbid out of the summary.
- Say whether the review now covers the new commit, and list what was not re-run and why its code is unchanged.

## Reading generated report text for derived numbers

Search the Markdown with a Python regular expression over sentences (long alternations with bounded repeats exceed the search tool's limits). List every sentence holding a duration, a count or a cost, and check each against the frozen index arithmetic. Check derived slopes and extrapolations by hand: when all inputs shift by one sample the slope cannot tell which sample was used, so read the code for those.

## Added 2026-12-19 (E003)

- Pair checks (stationarity, timing, delay identities) fire only on differences between trajectories. Moving a small amount just over half a tolerance between two sites in two trajectories, in opposite senses, keeps the number and each trajectory's agreement with the reference, and isolates the pair check.
- Plant propagated faults with frame 0 copied from the run, so a bitwise common-frame-0 check does not fire by accident.
- An in-process harness with family-filtered tables makes each corruption cost a fraction of a second; validate it with one full command-line control reproduced value for value.
- Never use Python's `max()` on values that may be NaN: the result depends on order. Give every ratio guard a zero-denominator rule.
- Per-link sign rules from a leading-order term fail in Gaussian tails, where higher orders dominate.
- A scratch screen is not a layout check, and an outcome without provenance can be tied to code only by reproducing it value for value.
