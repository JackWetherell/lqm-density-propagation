# claude-numerics notebook

Index only, one line per note. No note holds a number, result or residual from any experiment, or anything about how a reviewed implementation was built.

- [Deriving predictions for a driven lattice system](derive-first-method.md) — what to derive by hand for a driven lattice system before opening results, the reference-free guards, and which hand predictions can be trusted
- [Independent route: dense diagonalisation on the exchange-symmetric subspace](dense-subspace-route.md) — independent route by dense diagonalisation on the exchange-symmetric subspace, its self-checks, traps and measured cost
- [Independent route: inverse iteration and Chebyshev steps on the full product grid](stepping-route.md) — full-grid route with no ARPACK and no expm_multiply, its candidate-free validations, traps and measured cost, and the block expansion that serves several frames
- [Staying blind, and reading evidence](blindness-and-evidence-pitfalls.md) — reading order that keeps a review blind, freezing by hash or commit, planting corruptions so one check alone fires, scoring my own predictions, what a residual table can prove
- [Environment and tools, as verified](environment-verified.md) — interpreter and library versions, thread control, lint substitutes and mailbox commands, each with the date verified
- [Comparing nested boxes, and certifying a reference box](nested-box-comparisons.md) — difference field and source, exact relations that test nothing, square-root law, certifying with a larger box, which hand estimates held
- [Reviewing a reader of checked evidence](reviewing-a-reader.md) — freezing from definitions with a reproducible hash, comparing by kind and by series, attacking guards in one process, mutants in a scratch clone, where a report layer is usually unguarded
- [Freezing a route for a whole table-driven dataset](freezing-a-whole-dataset-route.md) — commit order, hand estimates that skip a test split, surviving a session restart that clears scratch, tests that carried weight, cost per family
- [Freezing before a model exists](freezing-before-a-model-exists.md) — commit order under session loss, exact architecture invariants to derive, three sources of expected values for a scorer, degenerate fault designs, what a small-subset floor measures
