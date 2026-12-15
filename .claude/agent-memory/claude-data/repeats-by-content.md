---
name: repeats-by-content
description: Counting repeated training examples from stored arrays, choosing a tolerance from two measured populations, leader clustering, a safe scalar pre-filter, multi-horizon examples and the second pass of a pair
metadata:
  type: reference
---

# Repeats by content, and multi-horizon examples

## 2026-12-14 · Counting repeated examples from the arrays

- **Predict first.** Work out the counts from the drive table alone (which drives share a past, which potentials are symmetric about the grid centre), write them to a file in scratch with a hash, then run the content count. Agreement is then evidence about both. The structural counter (`windows.census` with a horizon and a shared-prefix row) is a second, independent count for the shared pasts.
- **Choose the tolerance from two populations.** Measure (a) pairs that ought to be equal: a zero drive against its first frame, two drives before they part, a tilt against the reversed opposite tilt, and (b) the nearest pairs that ought to differ: the first frame after two drives part, and the largest one-step distance inside any stretch as long as an example. A tolerance belongs in the gap. Report a sweep of the count against the tolerance, so the reader sees the plateau and both of its edges.
- **Formula for the upper edge.** A drive that differs in one interval by a tilt F changes the next frame at second order in dt: delta n = -(dt^2 / 2) F n'(x), so D is about dt^2 F TV(n) / (4 N), with TV the total variation of the density. A single one-step distance can be far smaller than that at a turning point, which is why the test has to be on every frame of the example.
- **Agreement within a tolerance is not transitive.** Compare each example with leaders only (examples that repeated nothing), in a stated order. A chain of small steps then cannot merge distant examples. Pin it with a trajectory that drifts 0.4 tolerances per frame: leaders appear every third start, and a neighbour-chaining implementation leaves one.
- **A rule that only bites at the margin needs a built margin.** Whether a mirror image may lead other mirror images made no difference on exact copies, so a mutant survived. Three static densities, p, its reflection plus 0.8 tolerances, and p plus 1.6 tolerances, separate the two rules.
- **Safe pre-filter.** For any weights with |w| <= 1, |dx sum w (a - b)| <= dx sum |a - b| = 2 N D(a, b). Two such sums of one frame (an odd and an even weight) discard nearly every candidate before any frame is compared, with no false negative. Compare frames only for the survivors.
- **Exact drive equality by hashing.** Use the bytes of the drive rows as a dictionary key: equality is then exact, with no digest to trust. Add 0.0 first. A drive built as `on[:, None] * (F * x)` holds -0.0 wherever the row is off and x is negative, and -0.0 and 0.0 have different bytes.
- **Padded windows of a constant drive are all different.** The number of zero-padded rows changes with the start, so a nonzero constant drive gives a new drive window at each of the first `history` starts. A by-hand expectation that forgets this is wrong, as mine was.
- **Attribution needs an order.** Which of two equal examples is "the repeat" is a convention. Put the drives in the brief's table order so that the later, derived drive is the one counted, and say that the unique total does not depend on it away from the tolerance margin.
- **Precedence.** Count direct repeats first (identical model inputs), then mirror images among what is left. An example that is both is then counted once, as the stronger kind.

## 2026-12-14 · Reflection, again

- The mirror partner of a trajectory lies in the same system only if the static potential is symmetric under the reversal of the grid axis. Gate on that explicitly.
- A potential symmetric about a point c off the grid centre is a different case. Reflection about c is a reversal plus a shift of 2c/dx points. It moves the walls, turns a tilt F x into -F x + 2 F c (a uniform offset, so no drive row is equal) and does not map patches onto patches. Count such pairs apart, in density only.
- That pair is a free probe of the walls. The two trajectories are exact mirror images in an unbounded domain, so the time at which they part at a given D is the time at which the walls are felt at that level, with no second run. It measures the effect of the difference between the two wall distances, not of the walls as such.

## 2026-12-14 · Multi-horizon examples and the pair

- Starts with H targets under the stationary start: K - H + 1. One-step windows without padding for L input frames: K - L + 1. The two coincide when L = H, and they are different sets of starts. Say which one a quoted count is.
- With late horizons masked instead of dropped, a trajectory has sum over k of min(H, K - k) supervised frames.
- The second pass of a pair is the rollout pattern: hand `windows.window` the solver frames 0 ... k followed by one more row, and ask for interval k + 1. Put NaN in that row when the prediction lives in an autograd graph, so a forgotten substitution is loud. Never build it from the true array at k + 1: its newest row would be the first pass's target.
- `np.asarray` on a tensor that requires grad raises in PyTorch. Read, not run here, because the environment has no PyTorch.
- Later drive rows belong in a function of the drive alone. It takes no density, so it cannot leak one, and the window keeps its guarantee. The invariant that covers one step and many: no forecast of frame t depends on drive row t or later.

## 2026-12-14 · Timings (one BLAS thread, 128 points, 640 intervals)

- `windows.window` about 10 microseconds per call. Eight `windows.target` calls about 6.5 microseconds.
- The repeat counter on 168 trajectories: about 8 s, 30 to 60 ms per trajectory, linear in the number of systems, with systems that have a mirror pass at the upper end. Peak memory is one system's examples.
