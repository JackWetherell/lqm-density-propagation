"""How the network uses its history: two views of one sequence, for the monitor.

B, inside each block. Attention in block b changes row i of the residual stream x by

    Δx_i = Σ_{r ≤ i} c_{i←r} + b_O,    c_{i←r} = Σ_h α^h_{ir} W_O^h v^h_r,

where α^h is head h's attention, v^h_r its value vector at row r and W_O^h its slice of the output
matrix. `contributions` gives |c_{i←r}| / |x_i|: how much row r changes row i in that block, as a
fraction of row i's size, heads summed as vectors so they may cancel. This is the vector-norm
reading of attention of Kobayashi et al., "Attention is not only a weight: analyzing transformers
with vector norms", EMNLP 2020. It says nothing about what later layers do with the change.

C, end to end. `sensitivity` gives the Jacobian of the forecast on row i, the 255 rates z_i, with
respect to input row r in the model's own scaled units (each field divided by its training RMS):
|∂z_i/∂x̃_r|_F², as a share of |∂z_i/∂x̃|_F² over all rows. Squared Frobenius norms add over
columns, so the shares of a row add to one. It is exact: one backward pass per (row, rate) pair,
batched. It is a local linearisation at the given inputs.

Both are zero above the diagonal because of the causal mask. Neither touches the parameters'
gradients, the random state or the model's mode.
"""
from __future__ import annotations

import torch

from e3_model import N_FEATURES, N_RATES, Model


def contribution_vectors(model: Model, rows: torch.Tensor, kept: dict | None = None
                         ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """The vectors c_{i←r} (L, L, width) of every block, its input x (L, width) and its attention update Δx (L, width).

    `rows` (1, L, 383) are physical rows whose row 0 is the preparation. `kept` may hold the capture of
    an eval-mode forward pass over the same rows, to save running it again.
    """
    was_training = model.training
    model.eval()
    heads, width = model.config.heads, model.config.head_width
    vectors, inputs, updates = [], [], []
    with torch.no_grad():
        if kept is None:
            kept = {}
            model(rows.to(model.embed.weight.dtype), capture=kept)
        for b, block in enumerate(model.blocks):
            x = (kept["embed"] if b == 0 else kept[f"block{b - 1}.after_mlp"])[0]
            length = x.shape[0]
            value = block.attention.qkv(block.norm_attention(x[None]))[0].view(length, 3, heads, width)[:, 2]
            out = block.attention.out.weight.view(-1, heads, width)                    # width, heads, head width
            per_head = torch.einsum("rhw,ohw->hro", value, out)                         # what each row would add, per head
            weights = kept[f"block{b}.attention"][0]                                    # heads, L (target), L (source)
            vectors.append(torch.einsum("hir,hro->iro", weights, per_head))
            inputs.append(x)
            updates.append(kept[f"block{b}.after_attention"][0] - x)
    model.train(was_training)
    return vectors, inputs, updates


def contributions(model: Model, rows: torch.Tensor, kept: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """B: |c_{i←r}| / |x_i| as (blocks, L, L), and the whole attention update |Δx_i| / |x_i| as (blocks, L)."""
    vectors, inputs, updates = contribution_vectors(model, rows, kept)
    size = [x.norm(dim=-1).clamp_min(torch.finfo(x.dtype).tiny) for x in inputs]
    parts = torch.stack([c.norm(dim=-1) / s[:, None] for c, s in zip(vectors, size)])
    whole = torch.stack([d.norm(dim=-1) / s for d, s in zip(updates, size)])
    return parts.float().cpu(), whole.float().cpu()


def sensitivity(model: Model, rows: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """C: share of |∂z_i/∂x̃|_F² from each input row r, as (L, L) float64; row 0 (no forecast) is zero.

    `chunk` sets how many backward passes run together (512 needs about 3 GiB for L = 101).
    """
    was_training = model.training
    model.eval()
    length = rows.shape[1]
    device, dtype = rows.device, model.embed.weight.dtype
    sigma = model.input_scale().to(device)
    scaled = (rows.to(torch.float64) / sigma).to(dtype)[0]                              # L, 383: what the network reads
    pairs = torch.cartesian_prod(torch.arange(1, length, device=device), torch.arange(N_RATES, device=device))
    total = torch.zeros(length, length, dtype=torch.float64, device=device)
    with torch.enable_grad():                                                           # callers may hold no_grad
        for start in range(0, len(pairs), chunk):
            part = pairs[start:start + chunk]
            x = scaled.expand(len(part), length, N_FEATURES).clone().requires_grad_(True)
            z = model((x.to(torch.float64) * sigma).to(dtype))
            cotangent = torch.zeros_like(z)
            cotangent[torch.arange(len(part), device=device), part[:, 0], part[:, 1]] = 1
            gradient, = torch.autograd.grad(z, x, cotangent)                             # parameters' .grad untouched
            total.index_add_(0, part[:, 0], gradient.to(torch.float64).pow(2).sum(-1))
    model.train(was_training)
    row_total = total.sum(dim=1, keepdim=True)
    return torch.where(row_total > 0, total / row_total.clamp_min(torch.finfo(torch.float64).tiny), 0.0).cpu()
