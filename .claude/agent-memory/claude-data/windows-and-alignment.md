---
name: windows-and-alignment
description: Counting windows under the stationary start, content-level tests for future frames and drive alignment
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
- **Drive switch read from the density.** With m(t) = Δx Σ x n(x, t), Ehrenfest gives m″ = −∫ n ∂(v₀ + u)/∂x dx, because the interaction forces cancel. When u switches on or off between two intervals, m″ jumps by the drive term ∫ n ∂u/∂x dx, which is N·a for a tilt a·x and slightly less on a three-point grid. The centred second difference m[j+1] − 2m[j] + m[j−1] then steps by about half of (jump × Δt²) at each of the frames j = k_switch and j = k_switch + 1, and varies smoothly elsewhere. The largest third difference of m therefore locates the switch to one frame from the densities alone. Tried once on a linear-tilt pulse, where it localised the switch to a single frame. It needs a drive that exerts a net force on the density. An even u on a symmetric density gives no signal.
