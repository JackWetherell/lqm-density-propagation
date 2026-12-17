# claude-data notebook

Index only, one line per note. Entries are dated inside each note. Methods and pitfalls only, never results.

- [Tools and library behaviour, verified](tools-verified.md) — `.npz` hashes and headers, text-versus-binary tests, canonical JSON, NumPy random streams, pytest in scratch, mail helper, PDFs
- [The E000-style raw run as a dataset source](raw-run-precedent.md) — what an E000-style run directory gives a manifest and what it lacks
- [Windows and alignment](windows-and-alignment.md) — counting windows, horizon and shared prefixes, marker and Ehrenfest tests, broken builders as fixtures
- [Storage audits and deterministic manifests](audits-and-manifests.md) — auditing by allowlist, counting files that could hold a state, run manifest versus run record
- [Pitfalls](pitfalls.md) — reflection and families, duplicates that hashes miss, leak checks and split assignment, manifest screens, shared-checkout traps
- [Repeats by content, and multi-horizon examples](repeats-by-content.md) — tolerance from two measured populations, leader clustering, safe pre-filter, off-centre mirrors, pair windows
- [Checking a dataset against a training scheme](window-compatibility-checks.md) — alignment by the fourth difference of the first moment, a structural seal, slice and mutation-harness traps, costs
