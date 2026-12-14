# claude-model notebook

Index only. One line per note. Notes hold methods, pitfalls and verified tool behaviour, never experiment results.

- [Environment and PyTorch](environment-and-torch.md) — Holly's Python and GPU as queried on 2026-12-13, what installing PyTorch would change, and the read-only commands that showed it
- [Design arithmetic for the proposal v1.0 network](design-arithmetic.md) — formulas for token, parameter and activation-memory counts of the proposal v1.0 network, with the assumptions each count needs
- [Pitfalls](pitfalls.md) — traps in baselines, scoring, row alignment of predictions, warm-start scoring, precision, drive indexing and position inputs
- [What a brief must settle before model code](brief-checklist.md) — what an E001 or E002 brief has to pin down before a baseline or the transformer can be written, plus the scoring questions found on 2026-12-13
- [Testing forecast code without a model](testing-forecast-code.md) — marker arrays, test predictors, exact by-hand arithmetic, checks paired with broken inputs, a planted-fault runner in scratch, and verified NumPy, JSON and pytest behaviour
