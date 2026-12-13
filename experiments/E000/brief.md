# E000 · Validate the iDEA data path

> Transcribed by Claude Code from `Project-Workflow.pdf` v1.0 (12 Dec 2026), page 5, at base commit `a782c90`. Athena owns the content. The physics, output format and tolerances are frozen for E000. Changing any of them needs Jack's decision and a new brief revision.

**Question.** Can the local interacting solver reproduce an independent calculation at the same discretisation? Prepare one two-electron singlet ground state and reuse it for three drives.

**Decision it supports.** Whether local iDEA output is trustworthy enough to generate a small pilot.

## Fixed physics and output

Use atomic units and double precision. Place 79 interior points from −7.8 to +7.8 bohr at Δx = 0.2. Set Dirichlet walls at ±8. Use a three-point kinetic matrix with diagonal 1/Δx² and off-diagonals −1/(2Δx²). The spatial singlet factor is symmetric.

```text
v₀(x)  = −2 ∑ₐ exp[−(x − a)² / (2 × 1.1²)],   a = −1.5, +1.5
W(x,y) = 1 / (1 + |x − y|)
u(x,t) = s × 0.05 x   for 0 ≤ t < 1
```

Use sign order s = 0, +1, −1. Apply the perturbation per electron for 20 intervals. Set it to zero for the next 60 intervals. Sample at Δt = 0.05 from 0 through 4 inclusive. Split exactly at t = 1. Record the internal substeps and tolerances.

Save `idea.npz` with finite real arrays `x` (79,), `t` (81,), `signs` (3,) and `n` (3, 81, 79). The spin-summed density is in bohr⁻¹. Preserve the raw output and document conversions. Compare without renormalising. Use `README.md` for the reference and the check command.

## Acceptance tests on the full arrays

D(a,b) = Δx ∑ᵢ |aᵢ − bᵢ| / 4 for two electrons. Apply each threshold at the worst relevant time and sign.

| Check | Proposed pass condition |
| --- | --- |
| Particle number and positivity | \|Δx ∑ᵢ nᵢ − 2\| ≤ 10⁻⁸ and minimum density ≥ −10⁻¹² bohr⁻¹ |
| Independent reference | D(iDEA, CPU reference) ≤ 10⁻⁶ across all three trajectories |
| Stationary control | D(zero-drive density, its initial density) ≤ 10⁻⁶ |
| Reflection control | D(positive drive, spatially reversed negative drive) ≤ 10⁻⁶ |
| Deliberate errors | Swapped pulse signs and a frozen trajectory must each fail. |

## Evidence for Jack's decision

Include the run ID, code and solver revisions, command, timing, test log, residuals by sign and time, first and worst discrepancies, and a plot of first moment and D. Report any mismatch in the stencil or boundaries. A passing check supports a pilot on this grid. It establishes neither continuum accuracy nor learnability.

## Scope and stopping point

From `README.md` and workflow page 4. Keep the reference and the iDEA implementation independent, and never read reference arrays to construct outputs. Do not substitute another solver for iDEA. Keep a failing case. Do not train, scale up or change the frozen tolerances. Stop before pilot generation.
