---
name: npz-archives
description: How `np.savez` writes, what makes an archive byte-reproducible, and how to write one exclusively (NumPy 2.4.6, Python 3.11.4, 2026-12-13)
metadata:
  type: reference
---

# NPZ archives

Checked 2026-12-13 with NumPy 2.4.6 on Python 3.11.4, by reading `numpy.lib._npyio_impl._savez` and by writing files.

- `np.savez` streams each array straight into the zip with `zipf.open(name, "w", force_zip64=True)`. It makes no temporary file.
- Members created that way get `ZipInfo`'s default date, 1980-01-01, and `ZIP_STORED`. The bytes of the file therefore depend on the payload alone: one payload written twice, seconds apart, gave identical SHA-256 digests. A file hash is a content hash here. I had expected the clock to enter and it does not. Recheck after a NumPy or Python change, since `ZipFile.writestr` with a name would use the current time.
- `np.savez(file, allow_pickle=False, **arrays)` accepts an open binary handle. Opening the path with mode `"xb"` first gives exclusive creation, so an existing archive is never replaced. Remove a partial file only if this call created it: open before the `try`, clean up inside it.
- The keyword names `file` and `allow_pickle` cannot be array keys. Check the key set before calling.
- `np.load(path, allow_pickle=False).files` lists members in the order written.
- Type checks that matter before writing: `type(value) is np.ndarray` (a memory map or masked array is a subclass), `value.dtype == np.float64` (false for big-endian, float32, complex and object), and 0-d arrays of kind `"U"` for text. A Python `str` would be converted silently by `np.savez`, so reject it explicitly.
