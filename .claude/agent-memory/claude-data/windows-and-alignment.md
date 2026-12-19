---
name: windows-and-alignment
description: Counting windows under the stationary start and a horizon, shared prefixes, marker and Ehrenfest tests for future frames and drive alignment, broken builders as fixtures
metadata:
  type: reference
---

# Windows and alignment

## 2026-12-13 · Counting windows under the stationary start

For a trajectory with K intervals (K + 1 frames), window length L, stride 1 and one target per window:

- Window k, for k = 0 … K − 1, holds cells j = k − L + 1 … k. A cell with j ≥ 0 is (n[j], u[j]). A cell with j < 0 is (n[0], zero drive). The target is n[k + 1].
- There are K windows. Window k has max(0, L − 1 − k) padded cells, so min(L − 1, K) windows contain padding and K − L + 1 contain exact frames only.
- The last frame is only ever a target. Without the stationary start there would be K − L + 1 windows.
- Store the padded-cell count with each window, so that training, stationary-start scoring and warm-start scoring can be separated later.
- The padding is physically true only for a ground-state start with no drive before the first frame.

## 2026-12-13 · Test content, not only indices

A check such as "latest input index < target index" passes when the bookkeeping is right and the slicing is wrong. Two cheap content checks:

- **Marker trajectory.** Build windows from a synthetic trajectory with n[j] ≡ j at every grid point and u[k] ≡ k + 1. Every cell then states which frame and which interval it came from. The offset of one keeps the first real drive distinct from the zero drive of a padded cell.
- **Better markers (2026-12-13, second task).** Give the density an offset as well, n[j, i] = 100 + j + i/1000 and u[j, i] = 1000 + j + i/1000. Then n₀ cannot be mistaken for zero padding, and the per-column term catches a reversed or transposed grid axis. Build both sides with the same expression so that exact equality is a fair test.
- **Drive switch read from the density.** With m(t) = Δx Σ x n(x, t), Ehrenfest gives m″ = −∫ n ∂(v₀ + u)/∂x dx, because the interaction forces cancel. When u switches on or off between two intervals, m″ jumps by the drive term ∫ n ∂u/∂x dx, which is N·a for a tilt a·x and slightly less on a three-point grid. The centred second difference m[j+1] − 2m[j] + m[j−1] then steps by about half of (jump × Δt²) at each of the frames j = k_switch and j = k_switch + 1, and varies smoothly elsewhere. The largest third difference of m therefore locates the switch to one frame from the densities alone. Tried once on a linear-tilt pulse, where it localised the switch to a single frame. It needs a drive that exerts a net force on the density. An even u on a symmetric density gives no signal.

## 2026-12-13 · Second task: what worked when building and testing the window function

- **Cut the past off before indexing.** Take `n[:k + 1]` and `u[:k + 1]` first and index only those. Whatever the index arithmetic does afterwards, it cannot reach frame k + 1. A rollout in progress, which has no later frames, then gives the same window as the full trajectory by construction.
- **Copies.** Indexing with an integer array copies. A slice is a view, and a view handed to a rollout lets it overwrite the stored trajectory. Test with `np.shares_memory` and by writing into the result, for a history of one frame too.
- **Horizon.** With H predicted steps the last target is frame k + H, so k ≤ K − H. Refuse a negative k explicitly: NumPy would wrap it round to the end of the trajectory.
- **Broken builders as fixtures.** Write the contract check once as a function of a builder, then pass it the real builder and several one-fault copies: reads the next frame, drive one row late, drive one row early, zero padding, padding from a sliced trajectory, rows in reverse. Each copy must fail the same check.
- **Shared prefix of two drives on one system.** If two trajectories have the same drive rows before row q and so the same densities up to frame q, window k with its targets is the same example in both when k + H ≤ q. The inputs alone coincide up to k = q − 1, since window q already holds the differing drive row.
- **Census definitions that partition.** "Driven" means some drive row inside the window is nonzero, and the row of the interval about to begin counts as inside. "Zero drive" is the complement. "After the pulse" is the part of the complement whose oldest row lies beyond the last nonzero row, so a zero drive has none. Padding is an independent label.
- **Switch detector, as used.** Extend the first moment by one frame of stationary past, m[−1] = m[0]. The second difference at frame j is then proportional to (on[j] + on[j − 1]) / 2: full inside the pulse and half at each end. The first frame above a quarter of the maximum is the first driven interval, and the last such frame minus one is the last driven interval. The pulse must end before the final interval. Compare that span with the rows where the newest cell of each window carries a drive. A drive array shifted by one row either way then disagrees by exactly one.
- **Scaling sums.** Accumulate one partial sum per array and combine them with `math.fsum`. The result is then bit-identical under any order of the trajectories, which a manifest hash needs.
- **Held-out data in a fit.** The strongest test is a held-out mapping whose arrays raise when read, next to the extreme-value test.

## Added 2026-12-19 (E003)

- Markers of the form `i/1024` keep sums and differences exact for `array_equal` contracts; markers `k**2` make rate alignment visible, since linear markers give every difference the same value.
- A row builder that accepts F = R or R + 1 frames serves both training and rollout. Test it against every prefix, with everything after k poisoned with NaN.
