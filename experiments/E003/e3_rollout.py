"""Exact-history passes and autonomous propagation for the E003 model.

Brief: experiments/E003/brief.md, sections 3 and 4.

`propagate` is the single path for every continuation. It starts from states that are given
for frames 0 ... m (the solver's for a field-change branch, or the ground state alone for an
autonomous run from rest) and then appends one predicted state per call. Every call evaluates
the complete visible prefix without a cache, which is the reference any later cache must
reproduce. The state is carried in float64. The network sees float32.

Row layout, for K intervals:
    row 0       [n_0, j_0, v_stat]               preparation, position 0, j_0 = 0 from rest
    row k + 1   [n_k, j_k, v_stat + u_k]         interval k, position k, predicts (n_{k+1}, j_{k+1})
For an autonomous run from rest the given prefix is frame 0 alone with j_0 = 0, so the first
call sees rows 0 and 1 and the last call sees all K + 1 rows and reads u_{K-1}.
"""
from __future__ import annotations

import torch

from e3_model import N_LINKS, N_SITES, Model, default_positions


def rows_from_states(n: torch.Tensor, j: torch.Tensor, v0: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Rows (B, m + 2, 383) in float64 from states n (B, m+1, 128), j (B, m+1, 127), drive u (B, >=m+1, 128).

    Row 0 is the preparation [n_0, j_0, v0]; row k + 1 is [n_k, j_k, v0 + u_k] for k = 0 ... m.
    This is the brief's construction. j_0 is the ground state's current, zero up to rounding,
    and an autonomous run from rest passes exactly zero.
    """
    n, j, v0, u = (t.to(torch.float64) for t in (n, j, v0, u))
    frames = n.shape[1]
    preparation = torch.cat([n[:, :1], j[:, :1], v0[:, None]], dim=-1)
    intervals = torch.cat([n, j, v0[:, None] + u[:, :frames]], dim=-1)
    return torch.cat([preparation, intervals], dim=1)


@torch.no_grad()
def exact_history(model: Model, n: torch.Tensor, j: torch.Tensor, v0: torch.Tensor, u: torch.Tensor) -> dict[str, torch.Tensor]:
    """One parallel pass on the solver's history. Returns z (B, K, 255) and one-step forecasts.

    n (B, K+1, 128), j (B, K+1, 127), u (B, K, 128). The forecast for frame k + 1 uses the
    solver's state at frame k.
    """
    rows = rows_from_states(n[:, :-1], j[:, :-1], v0, u)
    z = model(rows.to(model.embed.weight.dtype))[:, 1:]
    n_next, j_next = model.next_state(n[:, :-1], j[:, :-1], z)
    return {"z": z, "n": n_next, "j": j_next}


@torch.no_grad()
def propagate(model: Model, n_given: torch.Tensor, j_given: torch.Tensor, v0: torch.Tensor,
              u: torch.Tensor, steps: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Continue from given states for frames 0 ... m with the model's own predictions.

    n_given (B, m+1, 128), j_given (B, m+1, 127), v0 (B, 128), u (B, K, 128) in physical units.
    Predicts frames m+1 ... m+steps (default up to K) and returns the full states (B, m+1+steps, ...)
    in float64, frames 0 ... m equal to the given ones. Only u_0 ... u_{m+steps-1} are read.
    """
    was_training = model.training
    model.eval()
    dtype = model.embed.weight.dtype
    n_states = n_given.to(torch.float64).clone()
    j_states = j_given.to(torch.float64).clone()
    first = n_states.shape[1] - 1
    total = u.shape[1]
    steps = total - first if steps is None else steps
    if steps < 0 or first + steps > total:
        raise ValueError(f"Cannot predict {steps} steps after frame {first} with {total} drive rows")
    rows = rows_from_states(n_states, j_states, v0, u)
    for k in range(first, first + steps):
        z = model(rows.to(dtype), default_positions(rows.shape[1]))[:, -1]
        n_next, j_next = model.next_state(n_states[:, -1], j_states[:, -1], z)
        n_states = torch.cat([n_states, n_next[:, None]], dim=1)
        j_states = torch.cat([j_states, j_next[:, None]], dim=1)
        if k + 1 < first + steps:
            row = torch.cat([n_next, j_next, v0.to(torch.float64) + u[:, k + 1].to(torch.float64)], dim=-1)
            rows = torch.cat([rows, row[:, None]], dim=1)
    model.train(was_training)
    return n_states, j_states


def rollout(model: Model, n0: torch.Tensor, v0: torch.Tensor, u: torch.Tensor,
            batch_size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Autonomous propagation from rest: given only n_0 (B, 128) and j_0 = 0, predict all K frames."""
    n_out, j_out = [], []
    for start in range(0, n0.shape[0], batch_size):
        part = slice(start, start + batch_size)
        n_given = n0[part, None]
        j_given = torch.zeros(n_given.shape[0], 1, N_LINKS, dtype=torch.float64, device=n0.device)
        n_states, j_states = propagate(model, n_given, j_given, v0[part], u[part])
        n_out.append(n_states)
        j_out.append(j_states)
    return torch.cat(n_out), torch.cat(j_out)


__all__ = ["rows_from_states", "exact_history", "propagate", "rollout", "branches", "N_SITES"]


@torch.no_grad()
def branches(model: Model, n: torch.Tensor, j: torch.Tensor, v0: torch.Tensor, u: torch.Tensor,
             u_alternative: torch.Tensor, branch_frame: torch.Tensor, steps: int) -> dict[str, torch.Tensor]:
    """Field-change test: two continuations from the same exact prefix, differing only in the field.

    For each trajectory, the solver's states for frames 0 ... b (b = `branch_frame`) are given to
    both branches. One continues under the actual drive `u`, the other under `u_alternative`,
    which equals `u` before row b. Returns both branches' states for frames b+1 ... b+steps,
    shape (T, steps, ...). Trajectories are grouped by b so that each call sees one prefix length.
    """
    out = {key: torch.empty(n.shape[0], steps, size, dtype=torch.float64, device=n.device)
           for key, size in (("n_actual", n.shape[-1]), ("j_actual", j.shape[-1]),
                             ("n_alternative", n.shape[-1]), ("j_alternative", j.shape[-1]))}
    for b in torch.unique(branch_frame).tolist():
        rows = torch.nonzero(branch_frame == b).flatten()
        if not torch.equal(u[rows, :b], u_alternative[rows, :b]):
            raise ValueError("The alternative drive must equal the actual drive before the branch")
        for name, drive in (("actual", u), ("alternative", u_alternative)):
            n_states, j_states = propagate(model, n[rows, : b + 1], j[rows, : b + 1], v0[rows], drive[rows], steps)
            out[f"n_{name}"][rows] = n_states[:, b + 1:]
            out[f"j_{name}"][rows] = j_states[:, b + 1:]
    return out
