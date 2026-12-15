---
name: design-arithmetic
description: Formulas for token, parameter, multiply-add and activation-memory counts of the proposed network against grid and patch size, with the assumptions each count needs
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

## Added 2026-12-14: the grid, the eight-frame readout and arithmetic per pass

Written as plain functions with tests in `<main>/experiments/E001/model_budget.py`. Formulas only here.

- With eight frames and patches of eight points the token count equals the grid size, L = G. A larger box at fixed spacing therefore raises the tokens in proportion and the attention maps with the square.
- The parameter count does not depend on G, because there is no position table. It does depend on the patch size, through d·V and the readout P·d + P.
- The eight-frame proposal applies the same readout to all L tokens instead of the newest G/P. That adds no parameter and (L − G/P)·d·P multiply-adds, which is negligible.
- Multiply-adds of one forward pass, matrix products only: L·V·d + B·(4·L·d² + 2·L·d·m + 2·L²·d) + L_read·d·P. The two L²·d terms are the scores and the weighted sum, each h·L²·d_h. Count it a second way from the shapes of the products, head by head, as the test.
- To keep the token count when the grid grows, choose a patch size that divides it. Listing the divisors of each candidate grid between 4 and 16 gives the options at a glance, each with its own V and readout width.
- A paired pass that backpropagates through the first prediction keeps both sets of activations, so it doubles stored activations as well as arithmetic.
- Counting a dataset against the parameters: give starts, supervised values (starts × horizon × G), distinct target values (trajectories × intervals × G) and families separately. Overlapping starts supervise the same value up to `horizon` times, so the first two overstate the data by different factors. Check the start counts against the window builder's own count in a test instead of trusting K − H + 1.
- Drive conditioning of the forecast rows was unspecified when this was written, so it is in no count. Say so beside any total.
