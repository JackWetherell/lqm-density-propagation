---
name: analysing-stored-trajectories
description: Methods and traps from writing analysis functions over stored trajectory archives - a sealed split, multi-frame baseline forecasts tied to the one-step rollout, a period estimator for short records, pooled covariances, and what the planted-fault run needed
metadata:
  type: reference
---

# Analysing stored trajectories without a model

2026-12-16, first task that analysed a dataset for a report (module plus tests, no figures). NumPy 2.4.6, pytest 9.2.0, one thread. Everything was run unless marked. Methods and traps only. Related: [[testing-forecast-code]], [[measuring-diversity]], [[pitfalls]].

## A sealed split

- Three barriers, each tested with its own broken input: the split name is refused, an archive is placed by its file name and passed over without being opened, and an opened archive is checked against the family ID it states before any array is read.
- To prove "never opened", put garbage bytes under the sealed family's archive names in a toy run directory. The analysis must still succeed, and `np.load` on the same file must fail.
- An archive named directly is a request and is refused. One found in a run directory is passed over and counted. Say which in the docstring, because the full dataset is one directory that holds all three splits.
- A lazily loaded `.npz` reads a member only on access, so reading the ID fields first costs nothing.

## Forecasting several frames with one-step baselines

- The h-step forecast of a one-step baseline equals a rollout seeded with the exact frames 0 ... k, bit for bit, if the later frames repeat the baseline's own arithmetic on the frames forecast so far (for linear extrapolation `2 * last - before`). The closed form `n[k] + h (n[k] - n[k-1])` agrees only to rounding. Test the bitwise version against `rollout.rollout` at every start.
- Calling the seeded rollout for every start works and is about 3.5 times slower, since each call copies the seed.
- The copy forecast's error at step h is the true change over h steps. So its error relative to the true change is one by construction, and comparing the two inside the code is a free alignment check between the forecast route and the target route.
- A ratio per window has a heavy tail where the true change passes near zero. Give the ratio of means beside it.
- Count the windows by hand before writing the assertion. Two of my three first-run failures were hand counts: `range(7, K - 7)` has K - 14 members, and a pulse that ends leaves free windows at both ends of the span, not one.

## Period of a short record

- Least-squares periodogram with a floating mean: fit `a + b cos + c sin` at each trial frequency and take the share of variance explained. For one clean sinusoid the share is one at its frequency and nowhere else, so the estimator is exact apart from the search.
- A parabola through three trial powers is biased by about one per cent when only 1.2 periods fit, because the peak is broad and lopsided there. A golden-section search between the neighbouring trial frequencies removed the bias (error below one part in ten thousand down to 1.03 periods in the record).
- "Less than one period" needs a rule that can be tested: start the trial grid one step below 1 / T and return no period when the largest power is at that first point or the refined frequency is below 1 / T. A drift that outweighs a faster oscillation is then reported as longer than the record, which is what "dominant" means. State it.
- A case with one period very close to the record length flips between "found" and "longer than the record" with small changes of the search. Expect it and say so.
- Removing the mean before the fit does not move the peak when a constant is fitted anyway. It only changes the share reported. A test of the peak position cannot see it. A test of the share on a signal with a large offset can.
- Cost: about 10 ms per signal of 600 samples at 16 trial frequencies per 1 / T up to eight samples per period.

## Pooled spans on a grid

- For frames as samples the covariance is only G by G, so every trajectory of a set can be used with no subsampling in time. Leave-one-family-out is one subtraction and one small eigendecomposition per family.
- A function that takes samples can be given `sqrt(eigenvalue) * eigenvector` rows of a covariance in their place. They have the same right singular vectors and squared singular values. Test the substitution against stacked samples.
- Toy designs: give trajectories unequal sizes or unweighted pooling passes for unit-weight pooling. Add a part outside the analysed region with its own time course or a missing crop adds no mode. Add a driven trajectory below the floor on a shape of its own or a missing resolved rule changes nothing.
- A rank beyond the numerical rank of a toy basis has no defined answer. Assert only at ranks the basis fills.

## Planted faults

- The tiny pipeline fixture records a Git revision and looks for the repository two directories above the module. A scratch copy has to sit at `<scratch>/copy/experiments/E001` with `git init` and one commit at `<scratch>/copy`, or the fixture errors before any test runs.
- 77 faults took 103 s. Four survived the first test file: two were missing assertions, two were equivalent because a second barrier catches the same case (a split that is refused earlier, a floor that undriven runs cannot exceed by construction). Name the equivalent ones and why.

## Cost

- Six families, 42 trajectories of 641 frames on 408 points, warm page cache: about 80 ms per trajectory for everything. The block forecasts through the shared window builder are 50 ms of that and the two period fits 19 ms. Loading one archive is about 20 ms for six fields.
- Statistics over 630,000 pooled windows by eight columns take under 0.1 s a table.
