"""The E003 network: a causal transformer that reads whole frames and predicts two rates.

Brief: experiments/E003/brief.md, section 3. Plan: experiments/E003/plan.md, section 2.

One sequence is a trajectory. Row 0 is the preparation [n0, 0, v_stat]. Row k + 1 is the
interval row [n_k, j_k, v_stat + u_k], which predicts the state one interval later. Each row
holds 383 physical values: 128 site densities (bohr^-1), 127 link currents (a.u.) and 128
site potentials (Ha). The network divides each field by its own training RMS (one positive
scalar per field, so signs, relative sizes and zero current are kept), projects to the width,
adds a learned marker to row 0 only, applies pre-LayerNorm causal blocks with rotary
positions on queries and keys, and reads out 255 dimensionless rates through a final
LayerNorm and a zero-initialised affine map. The physical update is done outside the network,
in `next_state`:

    n_{k+1} = n_k + h s_n z_n,    j_{k+1} = j_k + h s_j z_j.

The five scales and h are buffers, so they travel with every checkpoint.

Rotary positions (Su et al., RoFormer, 2021): within each head of width 64, coordinate i and
coordinate i + 32 form a pair rotated by angle p * base^(-i / 32), i = 0 ... 31, where p is the
row's position. Positions are 0, 0, 1, ..., K - 1, so the preparation and the first interval
share position 0 and the mask, built from row index, tells them apart.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

N_SITES = 128
N_LINKS = 127
DENSITY = slice(0, N_SITES)
CURRENT = slice(N_SITES, N_SITES + N_LINKS)
POTENTIAL = slice(N_SITES + N_LINKS, 2 * N_SITES + N_LINKS)
N_FEATURES = 2 * N_SITES + N_LINKS  # 383
N_RATES = N_SITES + N_LINKS  # 255
SCALE_NAMES = ("sigma_n", "sigma_j", "sigma_v", "s_n", "s_j")


@dataclass(frozen=True)
class Config:
    """Shape of the network. Width 256 is the E003 model; 512 and 768 keep heads of 64."""

    width: int = 256
    blocks: int = 4
    head_width: int = 64
    mlp_factor: int = 4
    rope_base: float = 10000.0
    marker_std: float = 0.02

    def __post_init__(self) -> None:
        if self.width % self.head_width or self.head_width % 2:
            raise ValueError(f"Width {self.width} must be a multiple of an even head width "
                             f"{self.head_width}")

    @property
    def heads(self) -> int:
        return self.width // self.head_width


def rope_angles(positions: torch.Tensor, head_width: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin of the rotary angles, shape (L, head_width / 2), float64 then cast."""
    pairs = head_width // 2
    frequencies = base ** (-torch.arange(pairs, dtype=torch.float64) / pairs)
    angles = positions.to(torch.float64)[:, None] * frequencies[None, :]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (i, i + d/2) of the last axis of x (..., L, d) by the given angles."""
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


def causal_mask(length: int, device: torch.device | None = None) -> torch.Tensor:
    """Boolean (L, L): True where a query row may read a key row, on and below the diagonal."""
    return torch.ones(length, length, dtype=torch.bool, device=device).tril()


class Attention(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.out = nn.Linear(config.width, config.width)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor,
                capture: dict | None = None, name: str = "") -> torch.Tensor:
        batch, length, _ = h.shape
        heads, width = self.config.heads, self.config.head_width
        q, k, v = self.qkv(h).view(batch, length, 3, heads, width).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if capture is None:
            joined = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(width)
            weights = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
            capture[f"{name}.attention"] = weights.detach()
            joined = weights @ v
        return self.out(joined.transpose(1, 2).reshape(batch, length, heads * width))


class Block(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(config.width)
        self.attention = Attention(config)
        self.norm_mlp = nn.LayerNorm(config.width)
        hidden = config.mlp_factor * config.width
        self.mlp = nn.Sequential(nn.Linear(config.width, hidden), nn.GELU(),
                                 nn.Linear(hidden, config.width))

    def forward(self, h, cos, sin, mask, capture=None, name=""):
        h = h + self.attention(self.norm_attention(h), cos, sin, mask, capture, name)
        if capture is not None:
            capture[f"{name}.after_attention"] = h.detach()
        h = h + self.mlp(self.norm_mlp(h))
        if capture is not None:
            capture[f"{name}.after_mlp"] = h.detach()
        return h


class Model(nn.Module):
    """Causal whole-frame transformer. `forward` maps physical rows to dimensionless rates."""

    def __init__(self, config: Config, scales: dict[str, float], h_au: float) -> None:
        super().__init__()
        missing = [name for name in SCALE_NAMES if name not in scales]
        if missing:
            raise ValueError(f"Scales lack {missing}")
        if not all(float(scales[name]) > 0 and math.isfinite(float(scales[name])) for name in SCALE_NAMES):
            raise ValueError("Every scale must be positive and finite")
        if not (h_au > 0 and math.isfinite(h_au)):
            raise ValueError("The interval length must be positive")
        self.config = config
        for name in SCALE_NAMES:
            self.register_buffer(name, torch.tensor(float(scales[name]), dtype=torch.float64))
        self.register_buffer("h_au", torch.tensor(float(h_au), dtype=torch.float64))
        self.embed = nn.Linear(N_FEATURES, config.width)
        self.marker = nn.Parameter(torch.randn(config.width) * config.marker_std)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.blocks))
        self.final_norm = nn.LayerNorm(config.width)
        self.readout = nn.Linear(config.width, N_RATES)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def input_scale(self) -> torch.Tensor:
        """Per-feature divisor (383,) built from the three field scales, float64."""
        return torch.cat([self.sigma_n.expand(N_SITES), self.sigma_j.expand(N_LINKS),
                          self.sigma_v.expand(N_SITES)])

    def forward(self, rows: torch.Tensor, positions: torch.Tensor | None = None,
                capture: dict | None = None) -> torch.Tensor:
        """Rates z (B, L, 255) for physical rows (B, L, 383) whose row 0 is the preparation.

        `positions` (L,) defaults to 0, 0, 1, ..., L - 2. The mask always follows row index.
        """
        batch, length, features = rows.shape
        if features != N_FEATURES:
            raise ValueError(f"Rows must have {N_FEATURES} features, got {features}")
        if positions is None:
            positions = default_positions(length)
        dtype = self.embed.weight.dtype
        x = (rows.to(torch.float64) / self.input_scale().to(rows.device)).to(dtype)
        h = self.embed(x)
        h = torch.cat([h[:, :1] + self.marker, h[:, 1:]], dim=1)
        if capture is not None:
            capture["embed"] = h.detach()
        cos, sin = rope_angles(positions.to(rows.device), self.config.head_width, self.config.rope_base)
        cos, sin = cos.to(rows.device), sin.to(rows.device)
        mask = causal_mask(length, rows.device)
        for index, block in enumerate(self.blocks):
            h = block(h, cos, sin, mask, capture, f"block{index}")
        z = self.readout(self.final_norm(h))
        if capture is not None:
            capture["output"] = z.detach()
        return z

    def next_state(self, n: torch.Tensor, j: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Physical update in float64: n + h s_n z_n and j + h s_j z_j."""
        z = z.to(torch.float64)
        return (n.to(torch.float64) + self.h_au * self.s_n * z[..., DENSITY],
                j.to(torch.float64) + self.h_au * self.s_j * z[..., N_SITES:])

    def scales(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in SCALE_NAMES} | {"h_au": float(self.h_au)}

    def describe(self) -> dict:
        return {"config": asdict(self.config), "scales": self.scales(), "parameters": count(self)}


def default_positions(length: int) -> torch.Tensor:
    """Rotary positions of a sequence that starts with the preparation: 0, 0, 1, ..., L - 2."""
    return torch.cat([torch.zeros(1, dtype=torch.long), torch.arange(length - 1, dtype=torch.long)])


def count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def normalised_rates(n: torch.Tensor, j: torch.Tensor, scales: dict[str, float], h_au: float) -> torch.Tensor:
    """Targets (B, K, 255): ((q_{k+1} - q_k) / h) / s_q, from float64 states (B, K+1, ...)."""
    rate_n = torch.diff(n.to(torch.float64), dim=1) / h_au / scales["s_n"]
    rate_j = torch.diff(j.to(torch.float64), dim=1) / h_au / scales["s_j"]
    return torch.cat([rate_n, rate_j], dim=-1)


def loss_terms(z: torch.Tensor, targets: torch.Tensor, weight_rows: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """The brief's objective on interval outputs: 0.5 MSE(z_n, r_n / s_n) + 0.5 MSE(z_j, r_j / s_j).

    `z` (B, L, 255) is the network output including the preparation row, which is dropped here.
    `targets` (B, L - 1, 255) are float64 normalised rates; the loss is computed in float32.
    `weight_rows` (B, L - 1) of 0 and 1 restricts both means to some rows (for diagnostics).
    """
    z = z[:, 1:].to(torch.float32)
    error = (z - targets.to(torch.float32)) ** 2
    if weight_rows is None:
        mean_n = error[..., DENSITY].mean()
        mean_j = error[..., N_SITES:].mean()
    else:
        w = weight_rows.to(torch.float32)[..., None]
        rows = w.sum().clamp_min(1.0)
        mean_n = (error[..., DENSITY] * w).sum() / (rows * N_SITES)
        mean_j = (error[..., N_SITES:] * w).sum() / (rows * N_LINKS)
    return {"loss": 0.5 * (mean_n + mean_j), "loss_n": mean_n, "loss_j": mean_j}
