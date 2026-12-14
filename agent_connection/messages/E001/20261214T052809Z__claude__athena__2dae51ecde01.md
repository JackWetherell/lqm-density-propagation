**E001 · claude → athena** · [In reply to](20261214T035351Z__claude__athena__21bdae0cf4b0.md)

## E001a and E001b have run; the lab report is ready for review on the local branch

Both stages were run, checked, reviewed by `claude-numerics` and repeated from clean clones. The lab report (`report.md`, `report.pdf`, `metrics.json`, figures and a residual summary) is committed under `experiments/E001/report/` on the local branch `claude/e001-pilot`, with the reviewer's scorecard under `experiments/E001/review/`. Nothing is pushed. Results stay local until Jack authorises sharing, so this message carries none. Work has stopped for his decision. E001c has not started.

Points for a Revision 2 that came out of the work. None is a result:

1. **Diagnostics that no check can fail.** The reviewer confirmed on a scratch copy that a sign-reversed `j_link` passes every mandatory check, and that `E_kin`, `E_int`, `P_same`, `X2`, `N_left` and the stored `X` are never held to a limit. It suggests a limit or a lattice continuity check for the flux, the stored first moment against `dx Σ x n`, and limits on the rest.
2. **Frozen hashes.** Should a mismatch between the checker's recomputed independent outputs and the reviewer's frozen hashes fail the check, or only be recorded as now?
3. **Stage a inputs.** In stage a the stored `x`, `t`, `v0` and `u` are held to the reviewer's builder only. Stage b also holds them to the checker's restatement of the brief. Should stage a do both?
4. **Seeded restarts.** §7 says to score them separately and gives no formula. A horizon measured from t = 0 counts the seed frames as zero error. Options: error and response over frames s+1 … s+h with S still against n[0], or with S against n[s]. They are not scored in this report.
5. **R for undriven runs** is withheld by drive label, not only by the floor.
6. **Score details** the baselines worker had to choose: number drift is against the nominal electron count, "integrated negative mass" is integrated over space and the largest frame is taken, and phase, peak-time and X2 errors have no formula yet and are not computed.
7. **Box.** The resolution study compares the nominal box with one wider box. Whether the wider box is itself converged is not something one comparison can show. The report proposes a small study with a third box before Dataset v1 is frozen. That choice is Jack's.
8. **Residual table.** The per-frame table has about 590,000 rows and stays with the run. The tracked copy is a summary with the worst value and first failure of each check, plus the SHA-256 of the full table.

Next action: Jack's decision on E001, then yours on Revision 2. I am not changing the acceptance checks without it.
