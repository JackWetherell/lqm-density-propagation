"""Independent CPU check for an iDEA adapter. Run from the project root.

python experiments/E000/reference.py
python experiments/E000/reference.py --check runs/E000/idea.npz

Uses the finite-grid Hamiltonian specified in brief.md. Requires NumPy and SciPy.
The compare mode recomputes the reference. Keep the iDEA implementation separate.
"""
import argparse
import csv
import sys
import numpy as np
from scipy.sparse import diags, kronsum
from scipy.sparse.linalg import eigsh, expm_multiply

SIGNS = np.array([0, 1, -1])
DT = 0.05
NORM_TOL = 1e-8
TV_TOL = 1e-6


def calculate(dx=0.2):
    x = np.linspace(-8, 8, round(16 / dx) + 1)[1:-1]
    t = np.arange(81) * DT
    v = -2 * sum(np.exp(-0.5 * ((x - c) / 1.1)**2) for c in (-1.5, 1.5))
    off = np.full(x.size - 1, -0.5 / dx**2)
    h = diags([off, 1 / dx**2 + v, off], [-1, 0, 1])
    w = 1 / (1 + np.abs(x[:, None] - x[None, :]))
    H = kronsum(h, h, format="csr") + diags(w.ravel())
    field = diags((0.05 * (x[:, None] + x[None, :])).ravel())
    energy, states = eigsh(H, k=1, which="SA", v0=np.ones(H.shape[0]), tol=1e-12)
    psi = states[:, 0]
    if np.linalg.norm(H @ psi - energy[0] * psi) > 1e-9:
        raise RuntimeError("Ground state failed its residual check")
    result = []
    for sign in SIGNS:
        # The pulse ends exactly at a step boundary. Avoid counting t=1 twice.
        a = expm_multiply(-1j * (H + sign * field), psi, start=0, stop=1, num=21)
        b = expm_multiply(-1j * H, a[-1], start=0, stop=3, num=61)
        Y = np.concatenate([a, b[1:]]).reshape(len(t), len(x), len(x))
        # Euclidean norm is one. The spin-summed density integrates to two.
        result.append(2 * np.sum(np.abs(Y)**2, axis=2) / dx)
    n = np.stack(result)
    if np.max(np.abs(dx * n.sum(axis=2) - 2)) > 1e-9:
        raise RuntimeError("Reference particle number failed")
    if np.max(np.abs(n[1] - n[2, :, ::-1])) > 1e-9:
        raise RuntimeError("Reference mirror symmetry failed")
    return x, t, n


def report(x, t, n):
    dx = x[1] - x[0]
    csvout = csv.writer(sys.stdout, lineterminator="\n")
    csvout.writerow(["sign", "time_au", "number", "first_moment_bohr", "tv_from_initial"])
    for sign, values in zip(SIGNS, n):
        for i in [0, 10, 20, 40, 80]:
            row = values[i]
            csvout.writerow([sign, t[i], f"{dx * row.sum():.10f}",
                             f"{dx * (x @ row):.10f}",
                             f"{0.25 * dx * np.abs(row - values[0]).sum():.10f}"])


def compare(path, x, t, n):
    with np.load(path, allow_pickle=False) as f:
        for name, want in (("x", x), ("t", t), ("signs", SIGNS), ("n", n)):
            val = f[name]
            if val.shape != want.shape or val.dtype.kind not in "fiu" or not np.isfinite(val).all():
                raise ValueError(f"Invalid {name}. Expected finite real values of shape {want.shape}")
            if name != "n" and not np.allclose(val, want, rtol=0, atol=1e-11):
                raise ValueError(f"Wrong grid or case order in {name}")
        m = f["n"].astype(float)
    dx = x[1] - x[0]
    norm_error = np.max(np.abs(dx * m.sum(-1) - 2))
    tv = 0.25 * dx * np.abs(m - n).sum(-1)
    case, step = np.unravel_index(np.argmax(tv), tv.shape)
    zero_drift = 0.25 * dx * np.abs(m[0] - m[0, 0]).sum(-1).max()
    reflection = 0.25 * dx * np.abs(m[1] - m[2, :, ::-1]).sum(-1).max()
    print(f"Maximum number error {norm_error:.3e}, minimum density {m.min():.3e}")
    print(f"Maximum TV {tv.max():.3e} at sign {SIGNS[case]}, time {t[step]:.2f} a.u.")
    print(f"Zero-drive drift TV {zero_drift:.3e}, mirror residual TV {reflection:.3e}")
    ok = (norm_error <= NORM_TOL and tv.max() <= TV_TOL and m.min() >= -1e-12
          and zero_drift <= TV_TOL and reflection <= TV_TOL)
    print("PASS" if ok else "REVIEW")
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", metavar="CANDIDATE.npz", help="Check independent iDEA output")
    args = parser.parse_args()
    xx, tt, nn = calculate()
    if args.check:
        raise SystemExit(compare(args.check, xx, tt, nn))
    report(xx, tt, nn)
