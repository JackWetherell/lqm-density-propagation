---
name: derive-first-method
description: What to derive by hand for a driven lattice system before opening results, and which hand predictions can be trusted
metadata:
  type: reference
---

# Deriving predictions for a driven lattice system

Entries of 2026-12-13 and 2026-12-14. Methods only. Symbols: N electrons, grid spacing Δx, one-body potential v, uniform field F with sign s coupled to X = ∑ xᵢ, n the density, T the lattice kinetic operator.

## Checklist that worked

1. **Ground-state structure without computing.** A second-difference kinetic matrix plus a diagonal potential has non-positive off-diagonals. By Perron–Frobenius its lowest eigenvector is unique and nodeless, so it is invariant under every symmetry of H: exchange-symmetric and parity-even. No projection is needed to get the singlet. A ground state with a sign change is a bug. Conversely, a positive eigenvector is the ground state, which turns "residual plus positivity" into a proof.
2. **Symmetry maps between cases.** Find P with P H(s) P = H(s′) and P ψ₀ = ψ₀. That gives an exact relation between trajectories, whose numerical residual should be round-off. It also shows what a reflection-type control cannot test: the size of the response.
3. **Piecewise-constant drive.** The exact propagator is a product of exponentials. There is no time-ordering error, and substeps affect only the accuracy of each exponential. This stops being true for a drive that varies inside an interval.
4. **Short-time law.** For a field switched on suddenly, X(t) = −sNF[t²/2 − Ω²t⁴/24 + …] with Ω² = (1/N)∫ n₀ v″ dx. The interaction drops out by Newton's third law. This agrees with the single-mode form −s(NF/Ω²)(1 − cos Ωt) through t⁴, and with the f-sum rule.
5. **Lattice f-sum rule.** For the three-point stencil, [x, [T, x]] = 1 − Δx²T, so the initial curvature of X is −sF(N − Δx²⟨T⟩), slightly below the continuum value. With unnormalised stored diagnostics use N·norm² − Δx²·E_kin. The first driven sample tests the stencil, the drive amplitude and the interval length with no reference array. For another stencil, redo the double commutator. On a coarse grid the lattice term is several percent, which makes a coarse-grid run a sharp stencil test.
6. **Energy identity for a step pulse.** ⟨H₀ + sFX⟩ is conserved while the field is on, so the absorbed energy is −sF·ΔX on every frame of a constant segment. It needs stored energies. A spatial constant in the drive drops out. Evaluated on the intended segments it is also a timing check: a drive applied one interval off breaks it at a segment boundary by many orders above round-off.
7. **Pulse boundary from the output alone.** The discrete second difference of X is a triangle-weighted mean of X″ over two intervals. A sudden switch puts half of the jump F(N − Δx²⟨T⟩) at the boundary sample. The centred jump of the second difference, a[k+1] − a[k−1], peaks exactly at the switch frame. Pad a stationary past before frame 0 so that a pulse starting at interval 0 has an edge too. Budget for the X‴Δt term: I once quoted a tolerance that left it out and my own prediction missed.
8. **Size of a total-variation distance.** For a rigid shift δ of the density, D ≈ |δ|·∫|n′|dx / (2N). Charge transfer between wells gives a similar coefficient. Good to a factor of two. Use it to size planted errors. A timing error δτ at the end of a pulse gives ΔX ≈ NFδτ·sin(ω(t − t_off))/ω.
9. **Blind-spot matrix.** For each acceptance check, list the corruptions it cannot see by construction. Internal controls (number, positivity, stationarity, reflection, uniform shift) are unchanged by any fault applied consistently to both members of a pair: swapped signs, a frozen trajectory, a shifted drive. Only an external comparison sees those, and an external comparison cannot see a convention that both codes share. Reference-free guards: the sign of X, items 5, 6 and 7, and item 11.
10. **Time-reversal evenness.** With a real Hamiltonian and a real start, the density is even in time about the switch-on. So odd time derivatives vanish there (no t³ term), and a propagation run backwards in time, or a globally conjugated state, has exactly the same densities. No density check can see it. Only the current changes sign, so the guard is lattice continuity between stored n and the link current, plus a phase-gradient test of the current.
11. **Delayed-pulse identity.** A pulse that starts after a stationary lead-in gives the same trajectory as the undelayed pulse, delayed by the lead-in. It needs no reference. A one-interval shift late keeps the identity. A shift early breaks it when the undelayed pulse starts at interval 0, because that pulse loses an interval. A pulse starting at interval 0 cannot show an early shift at its on-edge at all, so ask for a delayed diagnostic.
12. **Strict sign over the whole pulse.** Starting from the ground state, the field-free energy cannot decrease, and by item 6 it changes by −sF·ΔX. So ΔX has the sign of −sF on every frame of the active segment, not just at first.
13. **Exact lattice quartic coefficient** (one electron, real ground state): Δx·∑ v″ᵢ ψᵢ₋₁ψᵢ₊₁ + Δx·∑ ψᵢψᵢ₊₁(vᵢ₊₁ − vᵢ)², with v″ the second difference. The continuum form ∫ n v″ from stored n is good on a fine grid and visibly off on a coarse one. Predict the leading term tightly and treat the quartic term as an estimate.

## How far to trust a hand prediction

- Quantities fixed by sum rules and short-time expansions: a few percent, and far better at the first driven sample.
- Shape-dependent quantities (peak heights, ∫|n′|, late-time response, turning points): a factor of two. Two-site and harmonic pictures assume localisation, so first check by hand whether the lowest one-body level lies above the barrier between wells. Quote wide ranges or compute.
- A single-Gaussian trial density gave a usable variational energy and kinetic energy, but its estimate of the mean curvature ∫ n v″ was low by a factor of a few. That integral cancels between regions of opposite sign, so give it a wide range.
- Added 2026-12-14: carry that range into everything derived from it. I gave the curvature a wide range and then quoted the static restoring force during the pulse as "a few percent" from the point estimate. It was several times larger. The edge frames and the centred jumps were unaffected, because the static force is continuous across the edge. Predict the jump, not the level.
- The relative correction to the short-time law grows as the square of the elapsed time. At two intervals it is four times the one-interval correction.
- Tail densities from WKB: an order of magnitude at best, and only for the static state. A driven tail is not bounded by its static value. I wrote that here once, then still quoted a small bound for the edge density under a sudden switch, and my own route exceeded it by more than an order. A sudden switch launches fast components that reach the wall within the run. Predict only "above the static tail" and measure.
- Give every prediction a range and say what sets the range.
- A phrase such as "within one frame" can mean a tolerance or a resolution. Under the tolerance reading a check may be unable to reject the very fault it is listed against. State the reading in the predictions and return both.
