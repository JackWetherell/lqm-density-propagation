---
name: design-arithmetic
description: Formulas for token, parameter and activation-memory counts of the proposal v1.0 network, with the assumptions each count needs
metadata:
  type: reference
---

# Design arithmetic for the proposal v1.0 network

2026-12-13. Derived from pages 3 and 4 of the proposal with plain arithmetic. No model was built, so every memory figure here is an estimate to be replaced by a measurement.

Symbols: G grid points, P points per patch, F frames, L = F·G/P tokens, d model width, h heads, m MLP width, B blocks, V values per token.

## Tokens

- V = (number of fields)·P + 2. The 2 is the patch centre and the relative time. Two fields give 18 and three give 26 at P = 8.
- L = 8 · 128 / 8 = 128. The readout gives (G/P)·P = 128 values from the newest 16 tokens.
- The design needs P to divide G. See [pitfalls.md](pitfalls.md) for the grid that does not.

## Parameters

The proposal states matrices only. Biases, the kind of normalisation and where it sits are assumptions, so name them with every count.

| Part | Weights | Biases if used |
| --- | --- | --- |
| Embedding | d·V | d |
| Attention, per block | 4·d² (query, key, value, output) | 4·d |
| MLP, per block | 2·d·m | m + d |
| LayerNorm, each | 2·d (gain and shift) | |
| Readout | P·d | P |

With d = 256, h = 8, m = 1,024, B = 4, pre-norm (two LayerNorms per block and a final one) and biases everywhere:

- one block is 263,168 + 525,568 + 1,024 = 789,760, and four are 3,159,040
- input A (V = 18): 4,864 + 3,159,040 + 512 + 2,056 = 3,166,472
- inputs B and C (V = 26): 6,912 + 3,159,040 + 512 + 2,056 = 3,168,520
- matrices only, no biases and no normalisation parameters: 3,152,384 for A and 3,154,432 for C

The input designs differ by d·(26 − 18) = 2,048 parameters, under 0.1 % of the total. A parameter-matched comparison of A, B and C needs no adjustment.

## Activation memory per example

Values kept for the backward pass, per block, if every intermediate is stored once:

    10·L·d + 2·h·L² + 2·L·m

The ten L·d terms are both normalisation outputs, the query, key and value, the attention output, its projection, the MLP output and the two residual sums. The h·L² terms are the attention scores and probabilities. The L·m terms are the MLP hidden layer before and after its activation.

What backward strictly needs is smaller, 8·L·d + h·L² + 2·L·m, because softmax keeps only its output and an addition keeps nothing.

In float32 at L = 128 this gives about 10 MiB (strict), 13 MiB (every intermediate) and 27 MiB (every intermediate plus a gradient of equal size, an upper bound). Weights, gradients and two Adam moments add about 48 MiB whatever the batch size.

The h·L² term grows fastest. At 32 frames (L = 512) the same formula gives about 101 MiB per example, 7.6 times the eight-frame figure for 4 times the tokens. A fused attention kernel may store less than this. Measure with `torch.cuda.max_memory_allocated()` on a small batch before trusting any of it.
