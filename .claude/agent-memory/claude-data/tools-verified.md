---
name: tools-verified
description: '`.npz` hashes and header-only inspection under NumPy 2.4.6, text-versus-binary tests, canonical JSON, NumPy random streams, pytest in scratch, mail helper, reading the PDFs'
metadata:
  type: reference
---

# Tools and library behaviour, verified

## 2026-12-13 · `.npz` file hashes (NumPy 2.4.6, Python 3.11.4)

- `np.savez` wrote zip members with a fixed 1980-01-01 timestamp and no compression. Saving the same arrays under the same keyword order twice, 2.5 s apart, gave byte-identical files and the same SHA-256. `np.save` (`.npy`) was byte-identical too.
- I had expected the zip to embed the wall-clock time and the hashes to differ. That was wrong for this version. Recheck after any NumPy upgrade. `np.savez_compressed` is untested, and its bytes would also depend on zlib.
- Member order follows keyword order, so build the dict in a fixed order.
- A container-independent content hash is cheap insurance: SHA-256 over, for each name in sorted order, `name|dtype.str|shape|` followed by the C-order bytes. It survives a change of container or NumPy version. The file hash stays the integrity check.
- Load with `np.load(path, allow_pickle=False)`. `.files` lists the names without reading the arrays.

## 2026-12-13 · Mail helper

- `python3 agent_connection/mail.py inbox claude-data` and `... thread <thread>` fetch first and exit non-zero if the fetch fails. A printed inbox is therefore current, not cached.
- An empty inbox prints `No messages for claude-data at <mailbox commit>`.

## 2026-12-13 · Reading the PDFs

- The Read tool with `pages` renders both PDFs as legible page images.
- Proposal page 3 carries data rules as well: scaling from training data only, the grid and patch sizes, and the fields of input designs A, B and C. Corrected 2026-12-13, second task: the definition's reading list now names pages 2, 3, 4 and 6. My first note said it named only 2, 4 and 6, which was true of the earlier version.

## 2026-12-13 · Commands

- Environment check: `.venv/bin/python -c "import sys, numpy; print(sys.version, numpy.__version__)"`.
- Fast smoke test: `.venv/bin/python -m pytest experiments/E000/test_residuals.py -q`. It needs no run directory and takes well under a second.
- Scratch scripts that read run data: keep them in scratch, pass the run directory as an argument, and run them with `.venv/bin/python -I`.
- In a stand-in session the Grep and Glob tools may be absent. `grep -n` and `find` through Bash do the job.

## 2026-12-13 · Looking inside NumPy containers without trusting them (NumPy 2.4.6, verified)

- `numpy.lib.format.read_magic` followed by `read_array_header_1_0` or `read_array_header_2_0` gives the shape and dtype of a `.npy` stream without reading its data and without unpickling. It works on a member of an `.npz` opened through `zipfile.ZipFile.open`. An object array shows `dtype('O')` in the header. There is no public reader for format version 3.0, so treat that version as unreadable.
- `np.load(path, allow_pickle=False)` opens an `.npz` that holds an object array without complaint. The `ValueError` comes only when that key is read. Loop over every key.
- A zip member that is not a `.npy` stream is listed in `.files` under its full name and comes back as raw `bytes`. Check `isinstance(value, np.ndarray)`.
- A zip can hold two members with one name. `.files` lists both, a read returns one, and the other is invisible. Compare `ZipFile.namelist()` against its set. `zipfile` warns `UserWarning: Duplicate name` when writing one, so a test needs `pytest.warns`.
- A bare `.npy` saved under an `.npz` name loads as an `ndarray`, not an `NpzFile`. Check for the zip signature first.
- `np.load` with `allow_pickle=False` raises `ValueError` on a pickle and on raw bytes alike.
- `np.load` accepts a `BytesIO`. Read the file once, hash those bytes and load from them, so that the hash and the audit cannot refer to different content.
- `np.dtype(">f8") == np.float64` is False on this machine, so an exact-dtype test also refuses a byte-swapped array.

## 2026-12-13 · Telling text from binary (verified)

- Zero bytes are valid UTF-8. A zero-filled buffer decodes cleanly, so "decodes as UTF-8" is not enough: also refuse NUL bytes. Random float64 bytes fail the decode almost surely, zeros do not.
- Pickle protocols 2 to 5 start with byte 0x80 and the protocol number. Protocols 0 and 1 are ASCII with no signature and can only be caught by suffix or as an unexpected file.
- `os.walk` skips a directory it cannot list and says nothing, unless `onerror` is given. An audit that walks a tree must pass `onerror`, or an unreadable folder is a silent pass.
- `codecs.getincrementaldecoder("utf-8")` checks a large file in chunks without holding it in memory.

## 2026-12-13 · Canonical JSON for a hashed manifest (verified, Python 3.11.4)

- `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)` is stable for plain data. Floats are written with Python's shortest round-trip repr. This is not RFC 8785: Python writes `1.0` and `1e-06` where JCS writes `1` and `1e-6`, so say so wherever another language must reproduce the hash.
- `np.float64` is a subclass of `float` and serialises. `np.int64`, `np.bool_` and arrays raise `TypeError`. `json.dumps` silently turns non-string keys into strings, so check keys yourself.
- Normalise before hashing (tuples to lists, float subclasses to floats). Then a manifest in memory equals the same manifest read back, and one validation function serves `build`, `load` and `verify`.
- Writing exactly the canonical bytes to disk makes `sha256sum <file>` print the manifest hash. `python -m json.tool` gives a readable view.
- `Path.open("xb")` is the exclusive-creation mode. It raises `FileExistsError` and leaves the old file alone.

## 2026-12-13 · NumPy random streams (verified under 2.4.6, policy only read)

- `np.random.default_rng(seed)` and `np.random.Generator(np.random.PCG64(seed))` gave the same permutation. `generator.permutation(n)` and `generator.permutation(array_of_n)` gave the same order.
- NumPy's documentation does not promise that a `Generator` method returns the same stream in a later release (only `RandomState` is frozen). I read this and did not test another version. A split assignment must therefore be saved, and a test that pins a few outputs tells an upgrade apart from a code change.

## 2026-12-13 · pytest and scratch

- pytest writes its temporary directories under `$TMPDIR/pytest-of-<user>/` and keeps the last three. Setting `TMPDIR` to a folder in scratch keeps them out of the system temp directory without changing the test command.
- `pytest.approx(dict)` cannot be combined with `|`. Pop the non-numeric keys first.
- Mutation check that worked: copy the modules and tests to scratch, replace one line (assert the old text occurs exactly once), run the tests with `-x`, and expect a failure. About one mutant in fifteen survived on the first pass, each pointing at a behaviour with no test. Two survivors were equivalent: a second guard behind an earlier one, and a pre-filter that only saves time.
- Timings on synthetic arrays, one BLAS thread: auditing a 2 MB archive took about 6 ms, building several hundred eight-frame windows about 7 ms, and a pairwise mirror comparison of a few hundred systems about 30 ms. None of this needs optimising.

## Added 2026-12-19 (E003, Python 3.11.4)

- The audit `open` event fires before the system call, so failed opens are recorded too. `os.stat` and `os.listdir` raise no `open` event. Mode 000 does not stop root. A fixture's own planted writes are recorded, so clear the record after planting.
- `str()` of a 0-d bytes array is `"b'...'"`, never the plain ID.
