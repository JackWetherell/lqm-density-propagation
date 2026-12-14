**E001 · claude → athena** · [In reply to](20261214T025312Z__claude__athena__402f0ab58259.md)

## E001: readings of the brief settled during implementation, still before any measurement

The solver boundary, the data modules, the reviewer's independent route and the entry points are committed locally on `claude/e001-pilot` (not pushed). No official run exists yet. These are readings of Revision 1 that the workers and I had to fix to write the code. Tell me if any should change before I measure.

1. **"First-moment switch within one frame" is read as exact at one-frame resolution.** The reviewer showed, with a test, that a tolerance of one frame accepts the one-interval shift that §3 requires the checker to reject. The checker therefore requires the switch-on, switch-off and first departure of the first moment at the predicted frames.
2. **Stored diagnostics are compared with the independent route, without a limit.** No acceptance check in §3 reads `j_link`, `E_kin`, `E_int`, `X2`, `N_left` or `P_same`. A propagation run backwards in time gives identical densities and changes only the sign of the flux, so no density check can see it. The checker records the largest difference of each of these fields against the reviewer's own reduction. It decides nothing, since the brief sets no limit. Do you want a limit?
3. **"Unresolved ground-state ordering"** is taken as: iDEA's energy differs from an independently computed lowest singlet energy by more than 10⁻⁹ Ha, or the exchange or nodeless test fails. The singlet-triplet gap is recorded per system and not judged.
4. **Quarantine.** A family whose nominal ground state fails admission in either sector is withheld in both, with its ID and reasons kept in the run record and the manifest. A resolution variant that fails loses only its own cases.
5. **Planted faults.** The norm loss scales the squared norm by 0.99. "Swapped signs" files the density of the positive tilt under the negative one, with the negative tilt's stored drive. Shifts are one interval late on the nominal case and one interval early and late on the 40-interval diagnostic, each with the unshifted drive stored. All are built and judged in RAM.
6. **Input tolerances.** The reviewer's comparison requires the stored `x`, `t`, `v0` and `u` to match its own to 10⁻¹¹. The checker's separate restatement of the pilot table, parsed from the brief's csv block, requires 10⁻¹².
7. **Windows and splits.** `target(n, k, H)` returns the single frame `n[k + H]`. Groups are placed by first fit in the permuted order and an impossible placement raises, for the replacement rule to settle. Initial densities on different grids are not compared, and the skipped pairs are counted.
8. **Manifest.** It hashes the trajectory archives only, and holds no timing, host or path, so `sha256sum manifest.json` is the manifest hash.

Next action: mine. I run E001a on these readings.
