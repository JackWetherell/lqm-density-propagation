"""Windows, the two linked calls and the training loss of E002b (brief.md, section 3).

For a start k, call A reads the eight solver responses ending at frame k and forecasts
y[k+1] ... y[k+8]. Call B drops the oldest frame, appends A's first forecast paired with
drive row k+1, and forecasts y[k+2] ... y[k+9] with the same weights. No solver response
after frame k enters either call. The two calls share seven target frames, k+2 ... k+8.

    fit     = 0.5 * (MSE(A, y[k+1 ... k+8]) + MSE(B, y[k+2 ... k+9]))
    overlap = MSE(A2 ... A8, B1 ... B7)
    loss    = fit + lambda * overlap

All in units of the training RMS of y, every point and forecast step with equal weight, then
a weighted mean over the pairs of the batch.

A trajectory has 641 frames and 640 drive rows. Row j of the drive acts from frame j to j+1.
One call admits k = 0 ... 632 and a pair k = 0 ... 631.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

FRAMES, ROWS = 641, 640
HISTORY = 8
LAST_SINGLE_START = FRAMES - 1 - HISTORY       # 632: the eighth forecast is frame 640
LAST_PAIR_START = LAST_SINGLE_START - 1        # 631: call B's eighth forecast is frame 640


class Window(NamedTuple):
    """What a pair starting at k reads, in physical units. B is the batch.

    y_hist    (B, 8, 128)  y[k-7 ... k], zero where the frame is before the start
    u_hist    (B, 8, 128)  u[k-7 ... k], zero where the row is before the start
    v0        (B, 128)
    u_future  (B, 8, 128)  u[k+1 ... k+8], zero where the row does not exist
    y_target  (B, 9, 128)  y[k+1 ... k+9], zero where the frame does not exist
    target_ok (B, 9)       whether each target frame exists
    """

    y_hist: torch.Tensor
    u_hist: torch.Tensor
    v0: torch.Tensor
    u_future: torch.Tensor
    y_target: torch.Tensor
    target_ok: torch.Tensor


def gather(y: torch.Tensor, u: torch.Tensor, v0: torch.Tensor, trajectory: torch.Tensor,
           k: torch.Tensor) -> Window:
    """Assemble the windows of a batch of starts from stacked trajectories.

    `y` is (T, 641, 128), `u` is (T, 640, 128) and `v0` is (T, 128). `trajectory` and `k` are
    integer tensors of shape (B,). A start outside 0 ... 632 raises. History before frame 0
    is the stationary start: zero response with zero drive. Rows and frames past the end are
    zero and flagged, never wrapped.
    """
    if y.shape[1] != FRAMES or u.shape[1] != ROWS:
        raise ValueError(f"Need {FRAMES} frames and {ROWS} drive rows, got {y.shape[1]} and {u.shape[1]}")
    if k.numel() and (int(k.min()) < 0 or int(k.max()) > LAST_SINGLE_START):
        raise ValueError(f"A start must lie in 0 ... {LAST_SINGLE_START}, got "
                         f"{int(k.min())} ... {int(k.max())}")
    index = trajectory[:, None]
    past = k[:, None] + torch.arange(1 - HISTORY, 1, device=k.device)          # k-7 ... k
    exists = (past >= 0)[..., None]
    y_hist = y[index, past.clamp(min=0)] * exists
    u_hist = u[index, past.clamp(min=0)] * exists
    later = k[:, None] + torch.arange(1, HISTORY + 1, device=k.device)         # k+1 ... k+8
    u_future = u[index, later.clamp(max=ROWS - 1)] * (later <= ROWS - 1)[..., None]
    ahead = k[:, None] + torch.arange(1, HISTORY + 2, device=k.device)         # k+1 ... k+9
    target_ok = ahead <= FRAMES - 1
    y_target = y[index, ahead.clamp(max=FRAMES - 1)] * target_ok[..., None]
    return Window(y_hist, u_hist, v0[trajectory], u_future, y_target, target_ok)


def two_calls(model, window: Window) -> tuple[torch.Tensor, torch.Tensor]:
    """Run call A and call B. Returns their forecasts in scaled units, each (B, 8, 128).

    A[:, h-1] forecasts y[k+h]. B[:, h-1] forecasts y[k+1+h]. Call B's newest history frame
    is A's first forecast, with its gradient, paired with drive row k+1.
    """
    a = model(window.y_hist, window.u_hist, window.v0, window.u_future[:, :HISTORY - 1])
    first = (a[:, :1] * model.y_rms)                                           # y[k+1], predicted
    y_hist = torch.cat([window.y_hist[:, 1:], first], dim=1)
    u_hist = torch.cat([window.u_hist[:, 1:], window.u_future[:, :1]], dim=1)
    b = model(y_hist, u_hist, window.v0, window.u_future[:, 1:])
    return a, b


def terms(model, window: Window, weight: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Return `fit`, `fit_a`, `fit_b` and `overlap`, each a weighted mean over the batch.

    Every target of a training pair must exist: a pair past k = 631 raises, because an
    incomplete window is rejected and not averaged over what is left of it.
    """
    if not bool(window.target_ok.all()):
        raise ValueError(f"A training pair needs all nine target frames: k <= {LAST_PAIR_START}")
    a, b = two_calls(model, window)
    target = window.y_target / model.y_rms
    fit_a = ((a - target[:, :HISTORY]) ** 2).mean(dim=(1, 2))
    fit_b = ((b - target[:, 1:]) ** 2).mean(dim=(1, 2))
    overlap = ((a[:, 1:] - b[:, :HISTORY - 1]) ** 2).mean(dim=(1, 2))
    if weight is None:
        weight = torch.ones_like(fit_a)
    total = weight.sum()

    def mean(per_pair: torch.Tensor) -> torch.Tensor:
        return (weight * per_pair).sum() / total

    return {"fit_a": mean(fit_a), "fit_b": mean(fit_b), "fit": 0.5 * (mean(fit_a) + mean(fit_b)),
            "overlap": mean(overlap)}


def loss(model, window: Window, consistency: float, weight: torch.Tensor | None = None
         ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return fit + consistency * overlap, with the terms it is made of."""
    parts = terms(model, window, weight)
    return parts["fit"] + consistency * parts["overlap"], parts
