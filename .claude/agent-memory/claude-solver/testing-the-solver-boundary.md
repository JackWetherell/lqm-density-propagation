---
name: testing-the-solver-boundary
description: Tests that pinned an iDEA adapter, a reduction, a strict writer and a recipe table, and the pitfalls met on the way (2026-12-14)
metadata:
  type: reference
---

# Testing the solver boundary

Written 2026-12-13 after building an adapter, a reduction module and a strict archive writer. Methods only.

## Tests that carried weight

- **Row mapping, exactly.** Give every interval a different drive row. Check `psi[k+1] = expm(-i dt (H + U_k)) psi[k]` for each k with a dense `scipy.linalg.expm` and a Hamiltonian written out in the test. One test pins every row, the sign of the exponent and the time step. Add the single-interval kick too: frames up to k are bit for bit those of the free run, and frame k + 1 is not.
- **Capture what iDEA is given.** Monkeypatch `iDEA.methods.interacting.propagate` with a wrapper that records `v_ptrb` and `t` and calls the real function. Then assert on the recorded arrays.
- **Where the walls are.** Standing waves `sin(j pi (x + L) / (2 L))` sampled on the grid are exact eigenvectors of the truncated three-point matrix, with energy `(1 - cos(j pi dx / (2 L))) / dx**2`, only when L is one spacing beyond the last point. A constant state has kinetic energy `1 / dx` per coordinate from the two wall links, and zero for an operator without walls.
- **Lattice continuity.** `d n[i] / dt = -(j[i] - j[i-1]) / dx` with `j[i] = Im(conj(psi[i]) psi[i+1]) / dx` holds exactly for the three-point Hamiltonian with any diagonal potential. Test it by evolving a small system exactly (dense `eigh`), sampling finely and integrating the link flux with Simpson's rule. Use a coarse spacing so the spectrum is narrow and Simpson converges.
- **Physics checks that need no reference.** While a tilt of slope F is on, `X(t) - X(0) = -F (N - dx**2 E_kin(0)) t**2 / 2` to leading order (the lattice double commutator: the bond sum equals the norm minus `dx**2` times the kinetic energy). Over a constant-tilt segment the field-free energy changes by `-F (X(b) - X(a))` to rounding. The second difference of the first moment steps at the first and last driven frames.
- **No file is opened for writing.** `sys.addaudithook` with a module-level switch records every `open` event whose mode or flags write. Warm the imports first, switch it on around the solver calls, and include one deliberate write afterwards to show the hook sees writes. A hook cannot be removed, so make it inert when the switch is off.
- **A rejected payload creates no file.** Assert the directory is empty after every rejection, and patch `Path.open` to fail the test if the writer reaches it before the check.
- **End to end on a tiny grid.** Register a small variant and family in the recipe tables with `monkeypatch.setitem`, then run system, ground state, trajectory, payload and writer for both sectors in well under a second.
- **Mutation check in scratch.** Copy the modules and tests to scratch, change one line at a time (a sign, a row offset, a disabled check) and confirm a test fails. It takes under a minute for thirty mutants and shows which tests are decorative.

## Additions from a recipes task (2026-12-14)

- **Parse the protocol's own table** for expected sizes, as well as writing them by hand, so that a test fails when the document and the recipe drift apart. Keep the pattern loose about the prose columns.
- **A helper that asserts, applied to a wrong input.** Put the grid assertions in one function and call it under `pytest.raises(AssertionError)` on a shifted grid, another variant's grid and a wrong wall. That is the "input that must fail" for a check with no error path in the code.
- **Adjacency of cases that share a ground state** is one count: the system changes exactly once less than there are systems. Show that a regrouped list gives a different count.
- **Mutation copies need the documents too.** A scratch copy for mutants must hold every Markdown file the tests parse, beside the module and its imports. Select the new tests with `-k` and stop at the first failure.
- **Adding a variant to a shared table** is safe only if nothing iterates the table. Search for every use before adding, and tell the lead that fixtures which shrink variants by name will leave a new one at full size.
- **The parsed table did its job on a protocol revision.** When the protocol gained a row, the test that parses its table failed until the recipe followed. Update the by-hand values and the recipe together, and keep every must-fail input.
- **All nested pairs from one by-hand table.** A dict from (smaller, larger) to the first index of the block, half the difference of the point counts, drives one parametrised test: the grid, the static potential and every drive row on the block, the wall site just outside it, and the one-site-off control. A mutant that stops the tilt growing in the largest box only is caught by the by-hand drive over the whole box, not by any restriction to a block.

## Pitfalls

- Mixed dx definitions. `x[1] - x[0]` and `(x[-1] - x[0]) / (n - 1)` differ in the last digits. Check uniformity with the mean spacing, and weight sums with the same number the solver normalised with, or the squared norm carries a systematic offset at rounding level.
- A "doctored" state for an admission test should break one thing. Scaling breaks only the norm. An exact excited eigenstate with its own energy breaks only the node and the ordering. A small admixture of the opposite exchange parity breaks exchange symmetry and, through it, the residual.
- An admission function that must not raise needs a path for a wrong shape, a non-finite entry, a zero state and a failed independent eigensolve. Use `None`, not NaN, for what could not be computed, so the record stays strict JSON.
- Tests that run an eigensolver with an unseeded start vector vary at rounding level between runs. Leave three orders of magnitude between the observed value and the tolerance, and repeat the test file a dozen times before trusting it.

## Added 2026-12-19 (E003)

- Test a generator through its own call path. Holding stored archives to each other (P equal to Z through frame A, then different) catches a shifted drive that tests of the adapter alone miss: a mutant that propagated `np.roll(u, 1)` while storing the recipe's `u` passed every adapter-level test.
- An existence check backed by a later exclusive `mkdir` looks redundant under a mutant unless a test uses a directory that lacks the subdirectory.
- `def f(path=CONST)` binds the default at definition time, so monkeypatching the constant does nothing; pass it at the call sites a test must redirect.
- An audit hook on writes sees `/dev/null` opened by `platform.platform()`; exclude `os.devnull`. Verified with Python 3.11.4.
