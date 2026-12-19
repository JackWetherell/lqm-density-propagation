---
name: testing-forecast-code
description: Methods that worked for testing baselines, a rollout loop and forecast metrics in NumPy - marker arrays, exact by-hand arithmetic, checks paired with broken inputs, and a planted-fault runner in scratch
metadata:
  type: reference
---

# Testing forecast code without a model

2026-12-13, first task that produced code (NumPy baselines, rollout, metrics). All of this was run, on NumPy 2.4.6 and pytest 9.2.0. Related: [[pitfalls]], [[brief-checklist]].

## Shape of a test

- **A check is a function, and it is run twice.** Write `assert_<property>(thing)` once. Call it on the real object, then on a deliberately broken one inside `pytest.raises(AssertionError)`. A check that cannot fail on its broken input is not testing anything. Give the assertion a message naming the field (`"drives of interval 3"`) and use `match=` so the broken input fails for the intended reason and not an incidental one.
- **Marker arrays name their own row.** Use values from which the frame and grid index can be read. Two traps:
  - A marker linear in the frame index is reproduced exactly by linear extrapolation, so the baseline and a leaked target give the same numbers. A quadratic marker (`j**2 + g`) separates copy, linear and the truth by known integers.
  - Give the drive marker no zero row, so that a zero-padded row cannot pass for data.
- **Test predictors.** Four small ones covered everything:
  - "whole window": a weighted sum of every density row, every drive row and the relative times, with a different weight per row. It changes if any element changes or two rows swap. Normalise the weights or a long rollout overflows.
  - "drive-aware toy": `n[k+1] = n[k] + u[k]`. Build its true trajectory independently with `cumsum`, with the drive switched on a few intervals after the start. A cold rollout must reproduce it, the first frame that differs from n0 must follow the first nonzero drive row, and a drive shifted one row either way must fail.
  - "teacher": returns the true next frame and records each window. With it a rollout's frames equal the true ones, so its windows can be compared element for element with the dataset builder's windows on the full trajectory.
  - "cheats": closures over the trajectory that return the target, or add the next drive row. They are the positive controls for the causality check.
- **Causality check.** For each k, change (a) the target frame only, (b) frames after the target, (c) drive rows after k, each in a fresh copy, and require rows up to k + 1 unchanged. Report the three kinds separately. A cheat that reads the target shows up under (a) only, which confirms the check is specific.
- **Read-only fixtures.** `array.setflags(write=False)` on module-level test arrays makes any in-place write by the code under test raise, and stops one test damaging another's input.

## Exact arithmetic in by-hand values

- Dyadic values (multiples of a power of two) make sums, means and ratios exact, so tests can use `==`. With dx = 0.5 and one electron, D is a quarter of the summed absolute difference.
- `2*x - x == x` bit for bit for every finite float. So linear extrapolation from a stationary past returns n0 exactly, a cold rollout of it stays bitwise at n0, and its E equals S bitwise, giving R == 1.0 exactly. `|a - b|` is symmetric bit for bit, which is why E and S agree.
- To test a strict threshold `S > c * floor` exactly at the boundary, choose the floor as a power of two and construct S equal to `c * floor` (ten times a power of two is representable). A decimal floor such as 0.025 only hits the boundary by luck of rounding. `math.nextafter` gives the one-ulp neighbours for the pure-arithmetic function.
- A trajectory whose distance from n0 grows linearly in the frame index has a mean over frames 1 ... h of a known closed form, so the frame count behind a horizon can be read off S. That tests the horizon-to-frames mapping for two time steps without trusting the code.

## Planted-fault runner

- Copy the modules under test, the modules they import and the tests to `<scratch>`, replace one exact string per fault (assert it occurs once), run `pytest -q -x -p no:cacheprovider` there with `PYTHONDONTWRITEBYTECODE=1`, and count a nonzero exit as a kill. About fifty faults took under a minute on one thread. Nothing in the repository is touched.
- Faults worth planting: every slice bound (`[1:h+1]` against `[:h]`), row alignment of the output, the drive rolled one row each way, a window built from a slice of the frames, `>` against `>=`, a mean against a sum or a maximum, a missing `abs`, a missing `dx`, frame 0 included, each validation switched off, a NumPy scalar left in the output.
- Some faults are equivalent by design and cannot be killed. Passing the whole frame array to the builder instead of the rows that exist gives the same windows when the builder truncates first. Guard that structurally (hand over only existing rows, fill the rest with NaN) and say so, instead of hunting for a test.
- When a by-hand test fails on first run, check the hand value before the code. Both first-run failures in this task were mine: a forecast frame that happened to equal n0, and a floor chosen for one toy that left another toy unresolved. The fix was a corrected hand value with its arithmetic in a comment, never a looser assertion.

## Tool behaviour verified

- pytest's default import mode puts a test file's directory on `sys.path` when the directory has no `__init__.py`, so flat modules import each other by bare name. The tests ran unchanged in a scratch copy without the project's `conftest.py`.
- `np.float64` is a subclass of `float`: `isinstance(v, float)` and `json.dumps` both accept it. `np.int64` and `np.bool_` are rejected by `json.dumps`. To assert plain values use `type(v) is float`.
- `round(np.float64(x))` returns a Python `int` in NumPy 2.4.6.
- Python's `max(nan, x)` returns nan and `max(x, nan)` returns x. Validate before taking a maximum of measured values.
- `np.maximum(-a, 0.0)` can return -0.0, which prints as `-0.0` in JSON. `np.where(a < 0, -a, 0.0)` gives +0.0.
- `(i - c) * dx` grids: the difference of two neighbouring positions carries rounding of order 1e-15 relative; `(x[-1] - x[0]) / (G - 1)` recovered the nominal spacing exactly on the grid tried.

## Cost

- One thread, synthetic trajectory of the brief's nominal shape: the window builder dominates, at 11 to 16 microseconds per call for histories of 1 to 32 frames. Both baselines, one-step and cold rollout, plus scoring at a handful of horizons, came to about 40 ms per trajectory. Scoring one prediction is about 2 ms.

## Working in the shared checkout

- The branch head moved three commits during the task, because the lead committed other workers' files. The base commit in a task is where the work started, not a promise. Re-run the test command last and report the head it ran at.
- Editing my own files through a script instead of the Edit tool makes the harness report them as changed on disk. Check line counts against the edit before going on.

## Added 2026-12-19 (E003)

- Monkeypatching a function the model calls inside `forward` (`causal_mask`, `apply_rope`) plants an unmasked attention, a mask built from positions, or rotation of queries only, without editing the code under test.
- `register_forward_pre_hook` records each call's rows and positions inside a rollout; compare each bitwise with the data layer's builder on the generated prefix.
- PyTorch 2.16.0 SDPA on CPU: perturbations that keep the shape leave earlier rows bitwise equal in float32; different sequence lengths do not (about 2e-6 in float32, 4e-15 in float64), so compare truncated passes in float64 with a tolerance.
- An untrained model with a zero readout hides row-alignment faults; give the readout non-zero weights in cross-checks.
- Planted faults in another author's modules: copy their modules and your tests to scratch and point PYTHONPATH at the originals for the rest; pytest prepends the test directory, so the copies win.
- `np.errstate` does not silence `nanmean`'s "Mean of empty slice"; use `pytest.mark.filterwarnings` with the message.
