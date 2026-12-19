"""The E002b transformer: tokens, encoder, drive conditioning and readout (brief.md, section 2).

One call maps eight frames of history to eight forecasts of the induced density
y = n - n0 on the central 128 points.

Shapes, with B the batch: history `y_hist` and `u_hist` are (B, 8, 128), oldest frame first.
`v0` is (B, 128). `u_future` is (B, 7, 128), the drive rows k+1 ... k+7. The output is
(B, 8, 128): row h-1 is the forecast of y[k+h], in units of the training RMS of y.

What each forecast may see. The encoder sees the drive only through row k. Forecast h also
gets rows k+1 ... k+h-1, through a conditioning that scales and shifts the tokens of its own
row. The later rows are zeroed before anything mixes them, and nothing mixes rows after the
conditioning, so a change of u[k+4] cannot reach forecasts 1 to 4.

Hartree atomic units outside the network: y and n in bohr^-1, potentials in hartree, x in
bohr, times in a.u. Inside, y, u and v0 are divided by fixed training RMS values, without
centring, so zero stays zero. Positions, times and spacings enter in atomic units.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Config:
    """The architecture of decision 05 and the token layout of section 2."""

    n_points: int = 128        # central points of the stored grid
    patch: int = 8             # points per token
    history: int = 8           # frames in, and forecasts out
    width: int = 256
    heads: int = 8
    mlp_width: int = 1024
    blocks: int = 4
    condition_width: int = 32
    dx_bohr: float = 0.2
    dt_au: float = 0.05

    @property
    def patches(self) -> int:
        return self.n_points // self.patch

    @property
    def token_values(self) -> int:
        return 3 * self.patch + 4  # y, v0, u per point, then x, tau, dx, dt

    @property
    def n_tokens(self) -> int:
        return self.history * self.patches


class Attention(nn.Module):
    """Bidirectional multi-head self-attention over all tokens of the history."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, capture: dict | None = None, name: str = "") -> torch.Tensor:
        batch, tokens, width = x.shape
        q, k, v = (part.view(batch, tokens, self.heads, width // self.heads).transpose(1, 2)
                   for part in self.qkv(x).chunk(3, dim=-1))
        if capture is None:
            mixed = F.scaled_dot_product_attention(q, k, v)
        else:  # the same arithmetic written out, so the weights can be kept
            weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), dim=-1)
            capture[f"{name}.attention"] = weights
            mixed = weights @ v
            capture[f"{name}.head_outputs"] = mixed
        return self.out(mixed.transpose(1, 2).reshape(batch, tokens, width))


class Block(nn.Module):
    """One pre-LayerNorm block: x + attention(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(config.width)
        self.attention = Attention(config.width, config.heads)
        self.norm_mlp = nn.LayerNorm(config.width)
        self.mlp_in = nn.Linear(config.width, config.mlp_width)
        self.mlp_out = nn.Linear(config.mlp_width, config.width)

    def forward(self, x: torch.Tensor, capture: dict | None = None, name: str = "") -> torch.Tensor:
        x = x + self.attention(self.norm_attention(x), capture, name)
        if capture is not None:
            capture[f"{name}.after_attention"] = x
        hidden = F.gelu(self.mlp_in(self.norm_mlp(x)))
        x = x + self.mlp_out(hidden)
        if capture is not None:
            capture[f"{name}.mlp_hidden"] = hidden
            capture[f"{name}.after_mlp"] = x
        return x


class Model(nn.Module):
    """The eight-in, eight-out transformer with its fixed scales.

    Parameters
    ----------
    config
        The architecture.
    scales
        `y_rms`, `u_rms` and `v0_rms`, fitted on the training crop only, in bohr^-1, hartree
        and hartree. They are stored in the model and saved with every checkpoint.
    x_bohr
        The 128 positions of the crop, shape (n_points,).
    """

    def __init__(self, config: Config, scales: dict[str, float], x_bohr: torch.Tensor) -> None:
        super().__init__()
        if config.n_points % config.patch or config.width % config.heads:
            raise ValueError("The points must divide into patches and the width into heads")
        self.config = config
        for name in ("y_rms", "u_rms", "v0_rms"):
            value = float(scales[name])
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"Scale {name} must be positive and finite, got {value}")
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))
        x = torch.as_tensor(x_bohr, dtype=torch.float32)
        if x.shape != (config.n_points,):
            raise ValueError(f"x_bohr must have shape ({config.n_points},), got {tuple(x.shape)}")
        self.register_buffer("patch_centre_bohr", x.view(config.patches, config.patch).mean(dim=1))
        self.register_buffer("tau_au", (torch.arange(config.history, dtype=torch.float32)
                                        - (config.history - 1)) * config.dt_au)
        # Row h-1 of this mask keeps the first h-1 of the seven later drive rows.
        later = torch.arange(config.history - 1)
        self.register_buffer("allowed", (later[None, :] < torch.arange(config.history)[:, None])
                             .to(torch.float32))

        self.embed = nn.Linear(config.token_values, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.blocks))
        self.condition_in = nn.Linear((config.history - 1) * config.n_points, config.condition_width,
                                      bias=False)
        self.condition_out = nn.Linear(config.condition_width, 2 * config.width, bias=False)
        self.norm = nn.LayerNorm(config.width)
        self.readout = nn.Linear(config.width, config.patch)

    def tokens(self, y_hist: torch.Tensor, u_hist: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
        """Return the tokens, shape (B, 128, 28): by time, oldest first, then by position.

        Each token holds the eight values of y, of v0 and of u in its patch, then the patch
        centre, the relative time, dx and dt. Padded rows are zero in y and u and keep v0,
        position and relative time.
        """
        c = self.config
        batch = y_hist.shape[0]
        grid = (batch, c.history, c.patches, c.patch)
        y = (y_hist / self.y_rms).reshape(grid)
        u = (u_hist / self.u_rms).reshape(grid)
        v = (v0 / self.v0_rms).reshape(batch, 1, c.patches, c.patch).expand(grid)
        one = (batch, c.history, c.patches, 1)
        x = self.patch_centre_bohr.view(1, 1, c.patches, 1).expand(one)
        tau = self.tau_au.view(1, c.history, 1, 1).expand(one)
        dx = torch.full(one, c.dx_bohr, dtype=y.dtype, device=y.device)
        dt = torch.full(one, c.dt_au, dtype=y.dtype, device=y.device)
        return torch.cat([y, v, u, x, tau, dx, dt], dim=-1).reshape(batch, c.n_tokens, c.token_values)

    def condition(self, u_future: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the scale g and offset b of each forecast row, each (B, 8, 1, width).

        `u_future` is (B, 7, 128), rows k+1 ... k+7. For forecast h the rows from k+h on are
        zeroed first. The network has no bias and GELU(0) = 0, so forecast 1, which sees no
        later row, gets g = 0 and b = 0 exactly.
        """
        c = self.config
        batch = u_future.shape[0]
        scaled = u_future / self.u_rms
        masked = scaled[:, None, :, :] * self.allowed[None, :, :, None]   # (B, 8, 7, 128)
        hidden = F.gelu(self.condition_in(masked.reshape(batch, c.history, -1)))
        g, b = self.condition_out(hidden).chunk(2, dim=-1)
        return g[:, :, None, :], b[:, :, None, :]

    def forward(self, y_hist: torch.Tensor, u_hist: torch.Tensor, v0: torch.Tensor,
                u_future: torch.Tensor, capture: dict | None = None) -> torch.Tensor:
        """Return the eight forecasts in scaled units, shape (B, 8, 128).

        Multiply by `y_rms` for bohr^-1. The density is n0 + y: n0 never enters the network.
        With `capture` a dict, intermediate tensors are stored in it under stage names. The
        returned forecasts are the same with or without it.
        """
        c = self.config
        batch = y_hist.shape[0]
        tokens = self.tokens(y_hist, u_hist, v0)
        x = self.embed(tokens)
        if capture is not None:
            capture["tokens"] = tokens
            capture["embed"] = x
        for index, block in enumerate(self.blocks):
            x = block(x, capture, f"block{index}")
        rows = x.view(batch, c.history, c.patches, c.width)   # oldest row first: forecast 1
        g, b = self.condition(u_future)
        rows = (1 + g) * rows + b
        normed = self.norm(rows)
        out = self.readout(normed).reshape(batch, c.history, c.n_points)
        if capture is not None:
            capture["condition.g"], capture["condition.b"] = g, b
            capture["conditioned"] = rows
            capture["final_norm"] = normed
            capture["output"] = out
        return out

    def response(self, *args, **kwargs) -> torch.Tensor:
        """Return the forecasts of y in bohr^-1."""
        return self.forward(*args, **kwargs) * self.y_rms

    def describe(self) -> dict:
        """Return the configuration, scales and parameter counts by part."""
        counts = {
            "embed": count(self.embed), "blocks": count(self.blocks), "final_norm": count(self.norm),
            "readout": count(self.readout),
            "condition": count(self.condition_in) + count(self.condition_out)}
        encoder = counts["embed"] + counts["blocks"] + counts["final_norm"] + counts["readout"]
        return {"config": asdict(self.config),
                "scales": {name: float(getattr(self, name)) for name in ("y_rms", "u_rms", "v0_rms")},
                "parameters": {**counts, "encoder_with_readout": encoder,
                               "total": encoder + counts["condition"]}}


def count(module: nn.Module) -> int:
    """Return the number of trainable parameters of a module."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
