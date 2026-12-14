---
name: derive-first-method
description: What to derive by hand for a driven lattice system before opening results, and which hand predictions can be trusted
metadata:
  type: reference
---

# Deriving predictions for a driven lattice system

Entry of 2026-12-13. Methods only. Symbols: N electrons, grid spacing Δx, one-body potential v, uniform field F with sign s coupled to X = ∑ xᵢ, n the density, T the lattice kinetic operator.

## Checklist that worked

1. **Ground-state structure without computing.** A second-difference kinetic matrix plus a diagonal potential has non-positive off-diagonals. By Perron–Frobenius its lowest eigenvector is unique and nodeless, so it is invariant under every symmetry of H: exchange-symmetric and parity-even. No projection is needed to get the singlet. A ground state with a sign change is a bug.
2. **Symmetry maps between cases.** Find P with P H(s) P = H(s′) and P ψ₀ = ψ₀. That gives an exact relation between trajectories, whose numerical residual should be round-off. It also shows what a reflection-type control cannot test: the size of the response.
3. **Piecewise-constant drive.** The exact propagator is a product of exponentials. There is no time-ordering error, and substeps affect only the accuracy of each exponential. This stops being true for a drive that varies inside an interval.
4. **Short-time law.** For a field switched on suddenly, X(t) = −sNF[t²/2 − Ω²t⁴/24 + …] with Ω² = (1/N)∫ n₀ v″ dx. The interaction drops out by Newton's third law. This agrees with the single-mode form −s(NF/Ω²)(1 − cos Ωt) through t⁴, and with the f-sum rule.
5. **Lattice f-sum rule.** For the three-point stencil, i[T, x] is the centred-difference momentum and the uniform-field force per electron is F⟨1 − Δx²T⟩. The initial curvature of X is therefore −sF(N − Δx²⟨T⟩), slightly below the continuum value. The first driven sample tests the stencil with no reference array. For another stencil, redo the double commutator.
6. **Energy identity for a step pulse.** ⟨H₀ + sFX⟩ is conserved while the field is on, so the absorbed energy is −sF·X(t_off). It needs energies, which output files often do not record.
7. **Pulse boundary from the output alone.** The discrete second difference of X is a triangle-weighted mean of X″ over two intervals. A sudden switch-off puts half of the jump F(N − Δx²⟨T⟩) at the boundary sample. Adjacent second differences then differ by the half-jump plus X‴Δt. Budget for the X‴Δt term: I once quoted a tolerance that left it out and my own prediction missed.
8. **Size of a total-variation distance.** For a rigid shift δ of the density, D ≈ |δ|·∫|n′|dx / (2N). Charge transfer between wells gives a similar coefficient. Good to a factor of two. Use it to size planted errors. A timing error δτ at the end of a pulse gives ΔX ≈ NFδτ·sin(ω(t − t_off))/ω.
9. **Blind-spot matrix.** For each acceptance check, list the corruptions it cannot see by construction. Internal controls (number, positivity, stationarity, reflection) are unchanged by swapping signs or freezing a trajectory. Only an external comparison sees those, and an external comparison cannot see a convention that both codes share. Reference-free guards: the sign of X, item 5 and item 7.

## How far to trust a hand prediction

- Quantities fixed by sum rules and short-time expansions: a few percent.
- Shape-dependent quantities (peak heights, ∫|n′|, late-time response, turning points): a factor of two. Two-site and harmonic pictures assume localisation, so first check by hand whether the lowest one-body level lies above the barrier between wells. Quote wide ranges or compute.
- Tail densities from WKB: an order of magnitude at best, and only for the static state. A driven tail is not bounded by its static value.
- Give every prediction a range and say what sets the range.
