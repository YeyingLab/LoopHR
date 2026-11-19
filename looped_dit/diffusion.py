"""The Euler sampler of the flow-matching Looped-DiT.

The denoiser predicts the clean image x0; the velocity is (x0_hat - x_t) / (1 - t),
with 1 - t clamped at 0.05 near t = 1.
"""

from __future__ import annotations

import torch
from torch import nn

from .model import loop_convergence_map


def image_shape(image_size: int | tuple[int, int]) -> tuple[int, int]:
    """A sampler resolution: an int is a square, a pair is (height, width)."""
    if isinstance(image_size, int):
        return (image_size, image_size)
    if len(image_size) == 2:
        return (int(image_size[0]), int(image_size[1]))
    raise ValueError(f"image_size must be a side length or (height, width), got {image_size!r}")

@torch.no_grad()
def euler_sample(
    model: nn.Module,
    text: torch.Tensor,
    text_mask: torch.Tensor,
    image_size: int | tuple[int, int],
    steps: int = 100,
    cfg_scale: float = 6.0,
    noise_scale: float = 2.0,
    num_loops: int | None = None,
) -> torch.Tensor:
    """Euler integration from t = 0 (noise) to t = 1 (image) with classifier-free
    guidance; num_loops sets the loop depth (default: the trained depth).

    `image_size` is a side length or a (height, width) pair; a rectangular grid
    needs a model whose position grid was moved with `set_image_grid`.
    """
    image, _ = euler_sample_with_trajectory(
        model, text, text_mask, image_size, steps, cfg_scale, noise_scale, num_loops,
        save_predictions=False, save_loop_states=False,
    )
    return image


@torch.no_grad()
def euler_sample_with_trajectory(
    model: nn.Module,
    text: torch.Tensor,
    text_mask: torch.Tensor,
    image_size: int | tuple[int, int],
    steps: int = 100,
    cfg_scale: float = 6.0,
    noise_scale: float = 2.0,
    num_loops: int | None = None,
    save_predictions: bool = True,
    save_loop_states: bool = True,
    loop_map_loops: tuple[int, ...] = (2, 4),
    offload_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, dict[str, object]]:
    """euler_sample() that also records the sampling trajectory.

    Returns (image, trajectory) with

        trajectory = {
            "timesteps": [t_0, ..., t_{steps-1}],
            "pred_x0":   {t_i: clean-image prediction after CFG at t_i} or None,
            "loop_maps": {t_i: loop-convergence map [B, 1, grid, grid]} or None,
        }

    The predictions are the CFG-corrected x0 of the step that *starts* at t_i,
    so a later resolution can look up the reference of exactly its own timestep
    (timestep-aligned reference trajectory, see `highres.py`). They are stored on
    the CPU in `offload_dtype`, as are the loop maps, which measure how much the
    passes between `loop_map_loops[0]` and `loop_map_loops[-1]` still changed the
    image tokens. Recording keeps all parameters frozen: it only reads the
    predictions and loop states that the sampler already computes.
    """
    was_training = model.training
    model.eval()
    b = text.shape[0]
    device = text.device
    height, width = image_shape(image_size)
    x = torch.randn(b, 3, height, width, device=device, dtype=text.dtype) * noise_scale
    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    null_mask = torch.zeros_like(text_mask)
    amp_dtype = text.dtype if text.dtype in (torch.float16, torch.bfloat16) else torch.float32
    n = model.num_loops if num_loops is None else int(num_loops)
    # Loop maps need two passes that the run actually performs.
    wanted = tuple(sorted({int(r) for r in loop_map_loops if 1 <= r <= n})) if save_loop_states else ()
    if len(wanted) < 2:
        wanted = ()
    pred_x0: dict[float, torch.Tensor] = {}
    loop_maps: dict[float, torch.Tensor] = {}
    for i in range(steps):
        t0, t1 = ts[i], ts[i + 1]
        t = torch.full((b,), float(t0), device=device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=x.is_cuda and amp_dtype != torch.float32):
            if wanted:
                pred, states = model.forward_with_states(x, text, text_mask, num_loops=n, return_loops=wanted)
            else:
                pred = model(x, text, text_mask, num_loops=n)
            if cfg_scale != 1.0:
                pred_uncond = model(x, text, null_mask, num_loops=n)
                pred = pred_uncond + (pred - pred_uncond) * cfg_scale
        if save_predictions:
            pred_x0[float(t0)] = pred.detach().to("cpu", offload_dtype)
        if wanted:
            loop_maps[float(t0)] = loop_convergence_map(states[wanted[0]], states[wanted[-1]]).to(
                "cpu", offload_dtype
            )
        v = (pred - x) / (1.0 - t[:, None, None, None]).clamp_min(0.05)
        x = x + v * (t1 - t0)
    model.train(was_training)
    trajectory = {
        "timesteps": [float(t) for t in ts[:-1]],
        "pred_x0": pred_x0 if save_predictions else None,
        "loop_maps": loop_maps if wanted else None,
    }
    return x.clamp(-1, 1), trajectory
