# claude-model notebook

Index only. One line per note. Notes hold methods, pitfalls and verified tool behaviour, never experiment results.

- [Environment and PyTorch](environment-and-torch.md) — Holly's Python and GPU as queried on 2026-12-13, what installing PyTorch would change, and the read-only commands that showed it
- [Design arithmetic for the proposed network](design-arithmetic.md) — formulas for token, parameter, multiply-add and activation-memory counts against grid and patch size, with the assumptions each count needs
- [Pitfalls](pitfalls.md) — traps in baselines, scoring, row alignment of predictions, warm-start scoring, precision, drive indexing, position inputs and forecasting several frames at once
- [What a brief must settle before model code](brief-checklist.md) — what an E001 or E002 brief has to pin down before a baseline or the transformer can be written, plus the scoring questions found on 2026-12-13
- [Testing forecast code without a model](testing-forecast-code.md) — marker arrays, test predictors, exact by-hand arithmetic, checks paired with broken inputs, a planted-fault runner in scratch, and verified NumPy, JSON and pytest behaviour
- [Measuring the diversity of trajectories](measuring-diversity.md) — singular modes, Gram and covariance routes for example vectors, linear-response checks, leave-one-out spans, the traps in each and how to test them
- [Analysing stored trajectories](analysing-stored-trajectories.md) — a sealed split in three barriers, multi-frame baselines tied bitwise to the rollout, a period estimator for short records, pooled covariances, and what a planted-fault run of a fixture-backed test file needs
