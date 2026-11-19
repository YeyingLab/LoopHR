"""LoopHR: training-free high-resolution generation with a Looped-DiT.

The model is a pixel-space DiT trained at one resolution (512 x 512): its
position embedding is a fixed 2D grid, the image Q/K use a square 2D RoPE and
`unpatchify()` recovers a square image, so a larger canvas cannot be fed to it
directly. Instead every model forward stays at the native resolution and the
canvas is built from overlapping native windows:

    1. Reference stage   run the ordinary sampler at the native resolution and
                         keep the clean-image prediction of every timestep
                         (a timestep-aligned reference trajectory), plus a
                         loop-convergence map per timestep.
    2. Refinement stage  start from the reference prediction of the stage's
                         start time mixed with fresh noise, then, at every
                         timestep, predict the clean canvas with overlapping
                         native windows, fuse them with Hann weights, correct
                         the low frequencies towards the reference of the same
                         timestep, and take one Euler step on the whole canvas.
    3. Repeat            1024 -> 2048 -> 4096, each stage guided by the
                         trajectory of the stage before it. A canvas may also
                         be rectangular (16:9, 9:16, ...): the windows stay
                         square and native, only the canvas is not.

Nothing is trained or fine-tuned: only the inference procedure changes. The loop
structure is used as a training-free signal: the change of the hidden state
between two passes says where the model has not converged yet, which modulates
the guidance (loop-convergence map) and decides which windows get the full loop
depth (adaptive depth). Windows in flat regions (sky, plain background) take the
reference prediction instead of drawing new content, and the last stage returns
the clean prediction there, so empty areas stay clean.

A reference image from another base model (FLUX, SDXL, ...) can take the place of
the native sample (`loophr_from_image`).

Reading order
    loophr_sample               reference stage, then one pass per resolution
    loophr_from_image           the same stages, guided by an image of another model
      highres_refine_stage      t_start -> 1 on one canvas
        tiled_loop_predict      overlapping windows -> one clean canvas
          _run_min_loops        one model call: CFG by batching
    StageConfig / default_stages / make_highres_timesteps      resolution settings
    make_tile_coordinates, make_blend_window, extract_tiles, accumulate_tiles
                                                               window geometry
    lowpass_fft, ReferenceTrajectory, build_alpha_map, flat_keep_mask
                                                               the guidance itself
"""

from __future__ import annotations

import math
import time
from bisect import bisect_right
from dataclasses import dataclass, fields
from typing import Iterator, Mapping, NamedTuple, Sequence

import torch
import torch.nn.functional as F

from looped_dit.diffusion import euler_sample_with_trajectory
from looped_dit.model import LoopState, loop_convergence_score

EPS = 1e-6
# Lowest weight a blending window keeps at its border (see `make_blend_window`).
WINDOW_FLOOR = 1e-2
# Highest meaningful normalized cutoff: the corner of the frequency square.
MAX_CUTOFF = math.sqrt(0.5)

# ---------------------------------------------------------------------------
# Stage configuration
# ---------------------------------------------------------------------------


@dataclass
class StageConfig:
    """One refinement stage.

    size            canvas produced by this stage: a side length, or (height, width)
                    for a rectangular canvas such as 1080x1920 or 1920x1080. The
                    windows stay square and native (512 x 512), so any aspect ratio
                    works as long as both sides are at least one window
    steps           Euler steps from `t_start` to 1
    t_start         where this stage takes over from the previous resolution
    cfg_scale       classifier-free guidance of the stage
    alpha0          strength of the low-frequency (structure) guidance at t_start;
                    it decays linearly to 0 at t = 1
    beta0           strength of the velocity-change alignment at t_start (0 disables it)
    cutoff          low-pass cutoff in cycles per canvas pixel (Nyquist = 0.5) at
                    t_start; it decays linearly to `cutoff_end` over the stage
    cutoff_end      cutoff at t = 1 (None keeps `cutoff` constant)
    tile_size       native window size (default: the model's training resolution)
    stride          window stride; the overlap is tile_size - stride
    min_loops / max_loops
                    adaptive depth: every window runs `min_loops` passes, the
                    windows that have not converged continue to `max_loops`
    q_min / q_max   fraction of windows allowed `max_loops` at t_start and at t = 1
    lam / alpha_max spatial modulation of alpha by the loop-convergence map:
                    alpha(p) = clip(alpha * (1 + lam * M(p)), 0, alpha_max)
    tile_batch_size windows per model call (memory knob)
    fit_mode        how the reference is placed on a canvas of another aspect ratio:
                    "fit"      the reference keeps its aspect ratio in the centre and
                               the rest of the canvas is outpainted
                    "stretch"  the reference is resampled onto the whole canvas
                    "crop"     the reference is enlarged to cover the canvas and its
                               overflowing margins are cut
    feather         width (px) of the soft edge of the "fit" mask
    flat_threshold  flat windows take the reference instead of the prediction.
                    Every window is refined with the same prompt, so in dark or
                    empty background the windows would paint faint miniature copies
                    of the subject. Where the window-scale |Laplacian| of the first
                    refinement stage's clean prediction is below this threshold
                    (luminance in [0, 1]) the prediction is replaced by the
                    reference at every timestep (`flat_keep_mask`). The model still
                    runs on those windows, so this is not a compute saving. 0 disables it
    final_blend     return the clean prediction in the flat windows and x elsewhere,
                    where the remaining grain of x is texture (used by the last stage)
    """

    size: int | tuple[int, int]
    steps: int = 30
    t_start: float = 0.4
    cfg_scale: float = 5.5
    alpha0: float = 0.8
    beta0: float = 0.2
    cutoff: float = 0.2
    cutoff_end: float | None = None
    tile_size: int | None = None
    stride: int = 256
    min_loops: int = 2
    max_loops: int = 4
    q_min: float = 0.25
    q_max: float = 1.0
    lam: float = 1.0
    alpha_max: float = 1.0
    tile_batch_size: int = 2
    fit_mode: str = "fit"
    feather: float = 64.0
    flat_threshold: float = 0.0
    final_blend: bool = False

    @property
    def shape(self) -> tuple[int, int]:
        """The canvas as (height, width)."""
        return canvas_shape(self.size)


def canvas_shape(size: int | tuple[int, int] | Sequence[int]) -> tuple[int, int]:
    """Normalize a canvas size: an int is a square, a pair is (height, width)."""
    if isinstance(size, int):
        return (size, size)
    if len(size) == 2:
        return (int(size[0]), int(size[1]))
    raise ValueError(f"a canvas size is a side length or (height, width), got {size!r}")


def parse_canvas_size(text: str) -> int | tuple[int, int]:
    """Parse "1920x1080" (width x height) or "1080" (a square) from the command line."""
    parts = [part for part in str(text).lower().split("x") if part]
    if len(parts) == 1:
        return int(parts[0])
    if len(parts) == 2:
        width, height = (int(part) for part in parts)
        return (height, width)  # the canvas is stored as (height, width)
    raise ValueError(f"cannot parse the canvas size {text!r}; use WxH, for example 1920x1080")


# Per-resolution settings. All stages use a 50% window overlap (stride 256 for 512
# windows): with a 25% overlap the Hann weights are almost zero at the window
# borders and the fused canvas shows a grid.
#
# The cutoff is in cycles per canvas pixel, so each preset halves it with every
# doubling of the canvas, keeping the window-space wavelength it protects about
# constant. Within a stage it decays linearly (`cutoff` -> `cutoff_end`): the early
# steps are held to the reference structure, the late ones are free to add texture.
#
# The flat mask is computed once, from the clean prediction of the first refinement
# stage, and the 2048 and 4096 stages replace the prediction of the flat windows
# with the reference at every timestep. Only the 4096 stage blends its output.
_PRESETS: dict[int, dict[str, object]] = {
    1024: dict(steps=30, t_start=0.4, cfg_scale=5.5, alpha0=0.8, beta0=0.2, cutoff=0.15, cutoff_end=0.05, stride=256),
    2048: dict(steps=15, t_start=0.7, cfg_scale=5.0, alpha0=0.4, beta0=0.15, cutoff=0.10, cutoff_end=0.03, stride=256,
               flat_threshold=0.006),
    4096: dict(steps=15, t_start=0.7, cfg_scale=5.0, alpha0=0.4, beta0=0.15, cutoff=0.075, cutoff_end=0.02, stride=256,
               flat_threshold=0.006, final_blend=True),
}


def _preset_for(shape: tuple[int, int]) -> dict[str, object]:
    """Settings for a canvas: the preset of the closest side length."""
    side = max(shape)
    if side in _PRESETS:
        return _PRESETS[side]
    if side <= 1024:
        return _PRESETS[1024]
    if side <= 2048:
        return _PRESETS[2048]
    return _PRESETS[4096]


def default_stages(
    sizes: Sequence[int | tuple[int, int]] = (1024, 2048, 4096), **overrides
) -> list[StageConfig]:
    """Stage settings for `sizes`, preset per resolution.

    A size is a side length or a (height, width) pair. An override is either one
    value for every stage or a sequence with one entry per stage (for example
    `default_stages((1024, 2048), alpha0=(0.8, 0.4))`); None keeps the preset.
    """
    shapes = [canvas_shape(size) for size in sizes]
    if not shapes:
        raise ValueError("at least one target size is required")
    names = {f.name for f in fields(StageConfig)}
    stages = []
    for i, size in enumerate(sizes):
        kwargs = dict(_preset_for(shapes[i]))
        for key, value in overrides.items():
            if key not in names:
                raise KeyError(f"unknown stage setting: {key}")
            if isinstance(value, Sequence) and not isinstance(value, str) and len(value) == len(sizes):
                value = value[i]  # one entry per stage
            if value is not None:
                kwargs[key] = value
        stages.append(StageConfig(size=size, **kwargs))
    return stages


def make_highres_timesteps(t_start: float, t_end: float = 1.0, steps: int = 30) -> list[float]:
    """The stage's time grid, `steps` + 1 values from t_start to t_end."""
    if not 0.0 <= t_start < t_end <= 1.0:
        raise ValueError(f"need 0 <= t_start < t_end <= 1, got {t_start} and {t_end}")
    return torch.linspace(t_start, t_end, steps + 1).tolist()


# ---------------------------------------------------------------------------
# Tiling
# ---------------------------------------------------------------------------


def _axis_starts(length: int, tile_size: int, stride: int) -> list[int]:
    """Window starts along one axis, covering [0, length) completely.

    The last start is appended (not clamped) so that the edge window always
    exists: clamping it onto the previous one can leave the tail uncovered.
    """
    last = length - tile_size
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def make_tile_coordinates(height: int, width: int, tile_size: int, stride: int) -> list[tuple[int, int]]:
    """(y, x) start coordinates of the windows covering a height x width canvas."""
    if not 0 < stride <= tile_size:
        raise ValueError(f"need 0 < stride <= tile_size, got stride={stride}, tile_size={tile_size}")
    if height < tile_size or width < tile_size:
        raise ValueError(f"canvas {height}x{width} is smaller than the {tile_size} window")
    rows = _axis_starts(height, tile_size, stride)
    cols = _axis_starts(width, tile_size, stride)
    return [(y, x) for y in rows for x in cols]


_WINDOW_CACHE: dict[tuple, torch.Tensor] = {}


def make_blend_window(tile_size: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Separable Hann blending window -> [1, 1, tile_size, tile_size].

    Sampled at half-sample offsets, so that unlike the usual indexing it does not
    vanish at the border, and floored at `WINDOW_FLOOR`: a canvas corner covered by
    a single window would otherwise carry a weight of ~1e-10.
    """
    key = (tile_size, str(device), dtype)
    if key not in _WINDOW_CACHE:
        n = torch.arange(tile_size, device=device, dtype=torch.float32)
        w = 0.5 * (1.0 - torch.cos(2 * math.pi * (n + 0.5) / tile_size))
        w = w.clamp_min(WINDOW_FLOOR)
        _WINDOW_CACHE[key] = (w[:, None] * w[None, :]).to(dtype)[None, None]
    return _WINDOW_CACHE[key]


def extract_tiles(x: torch.Tensor, coords: Sequence[tuple[int, int]], tile_size: int) -> torch.Tensor:
    """Windows of a canvas [B, C, H, W] -> [B * K, C, tile, tile] (image-major)."""
    per_coord = [x[:, :, y : y + tile_size, x0 : x0 + tile_size] for y, x0 in coords]
    return torch.stack(per_coord, dim=1).flatten(0, 1)


def accumulate_tiles(
    tiles: torch.Tensor,
    coords: Sequence[tuple[int, int]],
    window: torch.Tensor,
    acc: torch.Tensor | None,
    wsum: torch.Tensor | None,
    shape: tuple[int, int],
    batch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add weighted window predictions into the canvas buffers (sum and weight sum)."""
    k = len(coords)
    tiles = tiles.reshape(batch, k, *tiles.shape[-3:])
    tile_size = window.shape[-1]
    if acc is None:
        acc = torch.zeros(batch, tiles.shape[2], *shape, dtype=tiles.dtype, device=tiles.device)
        wsum = torch.zeros(1, 1, *shape, dtype=tiles.dtype, device=tiles.device)
    for i, (y, x) in enumerate(coords):
        acc[:, :, y : y + tile_size, x : x + tile_size] += tiles[:, i] * window
        wsum[:, :, y : y + tile_size, x : x + tile_size] += window
    return acc, wsum


# ---------------------------------------------------------------------------
# Frequency and trajectory helpers
# ---------------------------------------------------------------------------

_MASK_CACHE: dict[tuple, torch.Tensor] = {}


def lowpass_mask(height: int, width: int, cutoff: float, device, dtype) -> torch.Tensor:
    """Ideal circular low-pass mask over normalized frequencies [width//2 + 1] of an rfft2."""
    key = (height, width, round(float(cutoff), 6), str(device), dtype)
    if key not in _MASK_CACHE:
        fy = torch.fft.fftfreq(height, device=device, dtype=torch.float32)[:, None]
        fx = torch.fft.rfftfreq(width, device=device, dtype=torch.float32)[None, :]
        _MASK_CACHE[key] = ((fy.pow(2) + fx.pow(2)) <= cutoff**2).to(dtype)
    return _MASK_CACHE[key]


def lowpass_fft(x: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Ideal low-pass filter with normalized cutoff (cycles per pixel, Nyquist = 0.5).

    The FFT treats the image as periodic, so filtering the raw canvas would make
    opposite edges ring against each other; the canvas is reflect-padded first and
    cropped afterwards.
    """
    if cutoff <= 0.0:
        return torch.zeros_like(x)
    if cutoff >= MAX_CUTOFF:
        return x
    height, width = x.shape[-2:]
    pad_h, pad_w = min(64, max(height // 4, 1)), min(64, max(width // 4, 1))
    padded = F.pad(x.float(), (pad_w, pad_w, pad_h, pad_h), mode="reflect")
    padded_height, padded_width = padded.shape[-2:]
    xf = torch.fft.rfft2(padded, dim=(-2, -1))
    xf = xf * lowpass_mask(padded_height, padded_width, cutoff, xf.device, xf.dtype)
    out = torch.fft.irfft2(xf, s=(padded_height, padded_width), dim=(-2, -1))
    return out[..., pad_h : pad_h + height, pad_w : pad_w + width].to(x.dtype)


def guidance_cutoff(cfg: StageConfig, progress: float) -> float:
    """Cutoff at `progress` in [0, 1] of the stage: linear from `cutoff` to `cutoff_end`."""
    if cfg.cutoff_end is None:
        return cfg.cutoff
    if not 0 <= cfg.cutoff_end <= cfg.cutoff:
        raise ValueError("require 0 <= cutoff_end <= cutoff")
    return cfg.cutoff_end + (cfg.cutoff - cfg.cutoff_end) * (1 - min(max(progress, 0), 1))


class ReferenceTrajectory:
    """A timestep-indexed sequence of tensors (clean predictions or loop maps).

    Values are kept off the GPU (they are only read back one timestep at a time)
    and interpolated linearly in time, so a stage can ask for the reference of its
    own timestep even though it samples a coarser time grid than the stage that
    produced the trajectory.
    """

    def __init__(self, timesteps: Sequence[float], values: Sequence[torch.Tensor]):
        if len(timesteps) != len(values):
            raise ValueError("timesteps and values must have the same length")
        if len(timesteps) == 0:
            raise ValueError("an empty trajectory cannot be interpolated")
        order = sorted(range(len(timesteps)), key=lambda i: float(timesteps[i]))
        self.timesteps = [float(timesteps[i]) for i in order]
        self.values = [values[i] for i in order]

    @classmethod
    def from_mapping(cls, mapping: Mapping[float, torch.Tensor]) -> "ReferenceTrajectory":
        items = sorted((float(t), v) for t, v in mapping.items())
        return cls([t for t, _ in items], [v for _, v in items])

    @staticmethod
    def wrap(obj: "ReferenceTrajectory | Mapping[float, torch.Tensor] | None"):
        """Accept a trajectory, a plain {t: tensor} mapping (as `diffusion` returns) or None."""
        if obj is None or isinstance(obj, ReferenceTrajectory):
            return obj
        return ReferenceTrajectory.from_mapping(obj)

    def __len__(self) -> int:
        return len(self.timesteps)

    def at(self, t: float, size: tuple[int, int] | int | None = None, device=None) -> torch.Tensor:
        """The trajectory value at time `t` (float32), resized to `size` and moved to `device`."""
        value = interpolate_reference_trajectory(self, t).to(device=device).float()
        if size is not None:
            shape = (size, size) if isinstance(size, int) else tuple(size)
            if tuple(value.shape[-2:]) != shape:
                value = F.interpolate(value, size=shape, mode="bicubic", align_corners=False)
        return value


def interpolate_reference_trajectory(
    trajectory: "ReferenceTrajectory | Mapping[float, torch.Tensor]", t: float
) -> torch.Tensor:
    """Linear interpolation of the trajectory at time `t` (clamped outside its range)."""
    traj = ReferenceTrajectory.wrap(trajectory)
    t = float(t)
    if len(traj) == 1 or t <= traj.timesteps[0]:
        return traj.values[0]
    if t >= traj.timesteps[-1]:
        return traj.values[-1]
    i = bisect_right(traj.timesteps, t)
    t0, t1 = traj.timesteps[i - 1], traj.timesteps[i]
    w = (t - t0) / (t1 - t0)
    return traj.values[i - 1] * (1.0 - w) + traj.values[i] * w


def feather_mask(mask: torch.Tensor, radius: float) -> torch.Tensor:
    """Soften the edge of a binary mask (two box passes, roughly Gaussian)."""
    radius = int(radius)
    if radius <= 1:
        return mask
    size = max(3, radius // 2 * 2 + 1)
    vertical = torch.ones(1, 1, size, 1, device=mask.device, dtype=mask.dtype) / size
    horizontal = torch.ones(1, 1, 1, size, device=mask.device, dtype=mask.dtype) / size
    out = F.conv2d(mask, vertical, padding=(size // 2, 0))
    return F.conv2d(out, horizontal, padding=(0, size // 2))


def place_reference(
    value: torch.Tensor, shape: tuple[int, int], mode: str = "fit", feather: float = 64.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Put a reference prediction on a canvas, possibly of a different aspect ratio.

    Returns (canvas, valid), where `valid` is 1 where the canvas really holds the
    reference and 0 where it was filled in; the guidance is multiplied by it.
    """
    if mode not in ("fit", "stretch", "crop"):
        raise ValueError(f"unknown fit_mode: {mode!r} (use fit, stretch or crop)")
    height, width = shape
    source_h, source_w = value.shape[-2:]
    if mode == "stretch":
        canvas = F.interpolate(value, size=(height, width), mode="bicubic", align_corners=False)
        return canvas, torch.ones(1, 1, height, width, device=value.device, dtype=value.dtype)
    scale = min(height / source_h, width / source_w) if mode == "fit" else max(height / source_h, width / source_w)
    scaled_h, scaled_w = max(int(round(source_h * scale)), 1), max(int(round(source_w * scale)), 1)
    scaled = F.interpolate(value, size=(scaled_h, scaled_w), mode="bicubic", align_corners=False)
    top = max((scaled_h - height) // 2, 0)
    left = max((scaled_w - width) // 2, 0)
    if mode == "crop":  # the scaled reference covers the canvas: keep the centre
        canvas = scaled[..., top : top + height, left : left + width]
        return canvas, torch.ones(1, 1, height, width, device=value.device, dtype=value.dtype)
    # "fit": the scaled reference leaves margins, extend the border into them
    pad = (max((width - scaled_w) // 2, 0), width - scaled_w - max((width - scaled_w) // 2, 0),
           max((height - scaled_h) // 2, 0), height - scaled_h - max((height - scaled_h) // 2, 0))
    canvas = F.pad(scaled, pad, mode="replicate")
    valid = torch.zeros(1, 1, height, width, device=value.device, dtype=value.dtype)
    valid[..., pad[2] : pad[2] + scaled_h, pad[0] : pad[0] + scaled_w] = 1.0
    return canvas, feather_mask(valid, feather)


def build_alpha_map(
    base_alpha: float,
    loop_map: torch.Tensor | None = None,
    size: tuple[int, int] | int | None = None,
    lam: float = 1.0,
    alpha_max: float = 1.0,
) -> torch.Tensor | float:
    """Spatially varying structure-guidance strength.

    Without a loop map this is the scalar alpha; with one, the regions where the
    extra loops still changed the hidden state are held closer to the reference,
    while converged (smooth) regions keep more high-resolution freedom.
    """
    if loop_map is None:
        return float(base_alpha)
    value = loop_map.float()
    if size is not None:
        shape = (size, size) if isinstance(size, int) else tuple(size)
        if tuple(value.shape[-2:]) != shape:
            value = F.interpolate(value, size=shape, mode="bilinear", align_corners=False)
    return (float(base_alpha) * (1.0 + float(lam) * value)).clamp(0.0, float(alpha_max))


def flat_keep_mask(image: torch.Tensor, threshold: float) -> torch.Tensor:
    """Keep weight in [0, 1] of shape [1, 1, H, W] for `StageConfig.flat_threshold`.

    `image` is [B, 3, H, W] in [-1, 1] (only the first sample is used). The
    |Laplacian| of its luminance is averaged over 65 px and mapped to 0 below
    `threshold` and to 1 above twice the threshold, then smoothed so the switch
    between refined and reference content is soft.
    """
    rgb = (image[:1].float() + 1.0) / 2.0
    g = (rgb * torch.tensor([0.299, 0.587, 0.114], device=rgb.device)[None, :, None, None]).sum(1, keepdim=True)
    lap = (4 * g - g.roll(1, 2) - g.roll(-1, 2) - g.roll(1, 3) - g.roll(-1, 3)).abs()
    h = F.avg_pool2d(lap, 65, 1, 32, count_include_pad=False)
    w = ((h - threshold) / threshold).clamp(0, 1)
    for _ in range(3):
        w = F.avg_pool2d(w, 17, 1, 8, count_include_pad=False)
    return w


# ---------------------------------------------------------------------------
# Tiled prediction
# ---------------------------------------------------------------------------


def _chunks(items: Sequence, size: int) -> Iterator[Sequence]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _run_min_loops(
    model,
    tiles: torch.Tensor,
    text: torch.Tensor,
    text_mask: torch.Tensor,
    batch: int,
    min_loops: int,
    model_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[torch.Tensor, LoopState, LoopState]:
    """Run the first `min_loops` passes of every window in one model call.

    tiles   [B*K, C, tile, tile] windows of one canvas, in the model dtype
    returns (x0 prediction [2*B*K, C, tile, tile] before CFG, the loop state after
    `min_loops - 1` passes, the state after `min_loops`)

    Classifier-free guidance is a batch dimension rather than a second call: the
    unconditional copies (all-zero text mask) come first, the conditional ones
    second. The prediction is kept before the CFG mix so that it stays aligned
    with the loop state, which also holds both branches.
    """
    k = tiles.shape[0] // batch
    text_rep = text.repeat_interleave(k, dim=0)
    mask_rep = text_mask.repeat_interleave(k, dim=0)
    x_in = torch.cat([tiles, tiles], dim=0)
    text_in = torch.cat([text_rep, text_rep], dim=0)
    mask_in = torch.cat([torch.zeros_like(mask_rep), mask_rep], dim=0)

    with torch.autocast("cuda", dtype=model_dtype, enabled=use_amp):
        state = model.encode_pre(x_in, text_in, mask_in)
        for r in range(1, min_loops):
            state = model.run_loop(state, r)
        previous = state  # the state before the last of the shared passes
        state = model.run_loop(state, min_loops)
        pred = model.decode(state)
    return pred, previous, state


def _resume_hard_windows(
    model,
    state: LoopState,
    pred: torch.Tensor,
    counts: torch.Tensor,
    sample: int,
    local: torch.Tensor,
    start: int,
    k: int,
    min_loops: int,
    max_loops: int,
    model_dtype: torch.dtype,
    use_amp: bool,
) -> None:
    """Continue one sample's selected windows to `max_loops` from their current state.

    `state` and `pred` hold the CFG branches of one chunk ([2*batch*k],
    unconditional first); `local` are chunk-local window indices of `sample` and
    `start` is the canvas-wide index of the chunk's first window. `pred` and
    `counts` ([batch, k_total]) are updated in place.
    """
    flat = torch.cat([local + sample * k, local + sample * k + (state.img.shape[0] // 2)])
    with torch.autocast("cuda", dtype=model_dtype, enabled=use_amp):
        hard_state = LoopState(state.img[flat], state.txt[flat])
        for r in range(min_loops + 1, max_loops + 1):
            hard_state = model.run_loop(hard_state, r)
        pred.index_copy_(0, flat, model.decode(hard_state))
    counts[sample, start + local] = float(max_loops)


@torch.no_grad()
def tiled_loop_predict(
    model,
    x: torch.Tensor,
    text: torch.Tensor,
    text_mask: torch.Tensor,
    tile_size: int,
    stride: int,
    cfg_scale: float = 6.0,
    min_loops: int = 2,
    max_loops: int = 4,
    q_fraction: float = 1.0,
    tile_batch_size: int = 2,
) -> tuple[torch.Tensor, dict]:
    """Predict the clean canvas with overlapping native-resolution windows.

    Returns (prediction [B, C, H, W], stats). The windows only vote on the clean
    image; the Euler step is taken once on the fused canvas.

    Adaptive depth: every window runs `min_loops` passes, then the `q_fraction` of
    all windows of the canvas whose loop state still changed most continue to
    `max_loops` from the state they are already in; the rest are decoded right
    away. A model without shared loop weights runs every window at full depth.
    """
    if x.shape[0] != text.shape[0] or x.shape[0] != text_mask.shape[0]:
        raise ValueError("x, text and text_mask must have the same batch size")
    batch, _, height, width = x.shape
    coords = make_tile_coordinates(height, width, tile_size, stride)
    x = x.float()
    window = make_blend_window(tile_size, device=x.device, dtype=torch.float32)

    adaptive = model.share_loop_weights and max_loops > min_loops
    if not adaptive:
        min_loops = max_loops = model.num_loops

    param_dtype = next(model.parameters()).dtype
    model_dtype = param_dtype if param_dtype in (torch.float16, torch.bfloat16) else torch.float32
    use_amp = x.is_cuda and model_dtype != torch.float32

    k_total = len(coords)
    acc: torch.Tensor | None = None
    wsum: torch.Tensor | None = None
    per_chunk: list[tuple[list[tuple[int, int]], torch.Tensor, LoopState]] = []
    scores: list[torch.Tensor] = []
    for chunk in _chunks(coords, max(1, int(tile_batch_size))):
        tiles = extract_tiles(x, chunk, tile_size).to(model_dtype)
        pred, previous, state = _run_min_loops(model, tiles, text, text_mask, batch, min_loops, model_dtype, use_amp)
        per_chunk.append((list(chunk), pred, state))
        if adaptive and q_fraction > 0.0:
            # difficulty of every window: how much the last pass still moved its loop
            # state, on the conditional half (the one that carries the prompt)
            score = loop_convergence_score(previous, state)
            n = batch * len(chunk)
            scores.append(score[len(score) - n :].reshape(batch, len(chunk)))

    counts = torch.full((batch, k_total), float(min_loops), device=x.device)
    if scores:
        # One top-q over every window of the canvas.
        score = torch.cat(scores, dim=1)  # [batch, k_total]
        n_hard = min(int(math.ceil(float(q_fraction) * k_total)), k_total)
        if n_hard > 0:
            _, top = score.topk(n_hard, dim=1)
            start = 0
            for chunk, pred, state in per_chunk:
                end = start + len(chunk)
                for b in range(batch):  # samples may select different windows of a chunk
                    sel = top[b][(top[b] >= start) & (top[b] < end)] - start
                    if sel.numel() > 0:
                        _resume_hard_windows(
                            model, state, pred, counts, b, sel,
                            start, len(chunk), min_loops, max_loops, model_dtype, use_amp,
                        )
                start = end

    for chunk, pred, _ in per_chunk:
        # classifier-free guidance, now that every exit has been collected
        guided = pred.reshape(2, batch * len(chunk), *pred.shape[-3:])
        guided = guided[0] + (guided[1] - guided[0]) * cfg_scale
        acc, wsum = accumulate_tiles(guided.float(), chunk, window, acc, wsum, (height, width), batch)

    merged = acc / wsum.clamp_min(EPS)
    stats = {
        "tiles": k_total,
        "mean_loops": float(counts.mean()) if counts.numel() else float(min_loops),
        "hard_tiles": int((counts > min_loops).sum()) if counts.numel() else 0,
    }
    return merged, stats


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


@torch.no_grad()
def highres_refine_stage(
    model,
    text: torch.Tensor,
    text_mask: torch.Tensor,
    reference: "ReferenceTrajectory | Mapping[float, torch.Tensor]",
    loop_maps: "ReferenceTrajectory | Mapping[float, torch.Tensor] | None",
    cfg: StageConfig,
    noise_scale: float = 2.0,
    offload_dtype: torch.dtype = torch.float16,
    keep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ReferenceTrajectory, dict]:
    """One resolution step: t_start -> 1 on a canvas of `cfg.size`.

    Returns (image, trajectory, info); the trajectory is the stage's own
    per-timestep clean prediction, which the next stage uses as its reference.

    `keep` is the mask of `flat_keep_mask` (any resolution, resized to the canvas).
    With `cfg.flat_threshold > 0` and no mask given, it is computed from the last
    value of `reference`.
    """
    tile_size = cfg.tile_size or model.image_size
    if tile_size != model.image_size:
        raise ValueError(f"the windows must have the model's native resolution {model.image_size}, got {tile_size}")
    shape = canvas_shape(cfg.size)
    if min(shape) < tile_size:
        raise ValueError(f"both sides of the canvas must be at least the window size {tile_size}, got {shape}")
    reference = ReferenceTrajectory.wrap(reference)
    loop_maps = ReferenceTrajectory.wrap(loop_maps)
    device = text.device
    ts = make_highres_timesteps(cfg.t_start, 1.0, cfg.steps)

    # Initialization: keep the composition of the reference, leave the details to
    # fresh noise. `valid` marks the part of the canvas that holds the reference:
    # outside it the stage outpaints, and the guidance there is faded out.
    ref_start, valid = place_reference(reference.at(ts[0], device=device), shape, cfg.fit_mode, cfg.feather)
    noise = torch.randn_like(ref_start) * noise_scale
    t_s = float(ts[0])
    x = t_s * ref_start + (1.0 - t_s) * noise

    prev_v = prev_v_ref = None
    trajectory: dict[float, torch.Tensor] = {}
    info: dict[str, list] = {"tiles": [], "mean_loops": [], "hard_tiles": [], "alpha": [], "cutoff": []}
    info["fit_mode"] = cfg.fit_mode
    info["reference_area"] = float(valid.mean())
    span = max(1.0 - float(cfg.t_start), EPS)
    if keep is None and cfg.flat_threshold > 0.0:
        keep = flat_keep_mask(reference.at(max(reference.timesteps), device=device), cfg.flat_threshold)
    if keep is not None:
        keep = F.interpolate(keep.to(device, torch.float32), size=shape, mode="bilinear", align_corners=False)
        info["zero_frac"] = float((keep < 1e-3).float().mean())
    for i in range(cfg.steps):
        t0, t1 = float(ts[i]), float(ts[i + 1])
        q = cfg.q_min + (cfg.q_max - cfg.q_min) * (t0 - cfg.t_start) / span
        q = min(max(float(q), 0.0), 1.0)
        pred_ref, _ = place_reference(reference.at(t0, device=device), shape, cfg.fit_mode, cfg.feather)
        pred_raw, stats = tiled_loop_predict(
            model,
            x,
            text,
            text_mask,
            tile_size=tile_size,
            stride=cfg.stride,
            cfg_scale=cfg.cfg_scale,
            min_loops=cfg.min_loops,
            max_loops=cfg.max_loops,
            q_fraction=q,
            tile_batch_size=cfg.tile_batch_size,
        )
        if keep is not None:
            # flat windows: the reference instead of new content
            pred_raw = keep * pred_raw + (1.0 - keep) * pred_ref.to(pred_raw.dtype)
        # Structure guidance fades out as the image forms, and is switched off
        # where the canvas has no reference to follow. It replaces the low band
        # of the prediction by the low band of the reference.
        base_alpha = cfg.alpha0 * (1.0 - t0) / span
        loop_map = loop_maps.at(t0, size=shape, device=device) if loop_maps is not None else None
        alpha_map = build_alpha_map(base_alpha, loop_map, size=shape, lam=cfg.lam, alpha_max=cfg.alpha_max)
        alpha_map = alpha_map * valid
        cutoff_t = guidance_cutoff(cfg, (t0 - cfg.t_start) / span)
        if cfg.alpha0 > 0.0 and cutoff_t > 0.0:
            pred = pred_raw + alpha_map * (lowpass_fft(pred_ref, cutoff_t) - lowpass_fft(pred_raw, cutoff_t))
        else:
            pred = pred_raw

        denom = max(1.0 - t0, 0.05)
        v = (pred - x) / denom
        # Velocity alignment: match the change of v to the change of the reference
        # velocity, only where the canvas holds the reference.
        v_ref = (pred_ref - x) / denom
        beta = cfg.beta0 * (1.0 - t0) / span
        v_aligned = v
        if beta > 0.0 and prev_v is not None:
            v_aligned = v + beta * ((v_ref - prev_v_ref) - (v - prev_v))
        prev_v, prev_v_ref = v_aligned, v_ref
        v = v + (v_aligned - v) * valid
        x = x + (t1 - t0) * v
        trajectory[t0] = pred.detach().to("cpu", offload_dtype)
        info["tiles"].append(stats["tiles"])
        info["mean_loops"].append(stats["mean_loops"])
        info["hard_tiles"].append(stats["hard_tiles"])
        info["alpha"].append(float(base_alpha))
        info["cutoff"].append(float(cutoff_t))

    if cfg.final_blend and keep is not None:
        image = (keep.to(x) * x + (1.0 - keep.to(x)) * pred).clamp(-1, 1)
    else:
        image = x.clamp(-1, 1)
    return image, ReferenceTrajectory.from_mapping(trajectory), info


class LoopHRResult(NamedTuple):
    """Output of `loophr_sample`: the final image plus what produced it."""

    image: torch.Tensor  # [B, C, H, W] in [-1, 1]
    stages: list[torch.Tensor]  # native-resolution image, then one per stage
    trajectory: ReferenceTrajectory
    loop_maps: "ReferenceTrajectory | None"
    info: dict


@torch.no_grad()
def loophr_sample(
    model,
    text: torch.Tensor,
    text_mask: torch.Tensor,
    stages: Sequence[StageConfig] | None = None,
    base_size: int | None = None,
    base_steps: int = 100,
    base_cfg_scale: float = 6.0,
    base_num_loops: int | None = None,
    target_sizes: Sequence[int | tuple[int, int]] = (1024, 2048, 4096),
    noise_scale: float = 2.0,
    loop_map_loops: tuple[int, ...] = (2, 4),
    offload_dtype: torch.dtype = torch.float16,
) -> LoopHRResult:
    """Sample at the native resolution, then refine to each target size.

    A target size is a side length or a (height, width) pair. The native stage
    always produces the model's square resolution; its trajectory is placed on the
    canvas of every later stage (see `StageConfig.fit_mode`).

    The flat mask is computed once, from the clean prediction of the first
    refinement stage, and shared by every later stage with `flat_threshold > 0`.

    Each stage hands the next one a reference whose low band is its clean-prediction
    trajectory and whose bands above the stage's cutoff come from the image it
    actually produced, so the texture a stage drew is carried forward instead of
    being re-derived from an upsampled prediction.
    """
    was_training = model.training
    model.eval()
    stages = list(stages) if stages is not None else default_stages(target_sizes)
    if not stages:
        raise ValueError("no refinement stages: nothing to do")
    base_size = int(base_size or model.image_size)
    image, trajectory = euler_sample_with_trajectory(
        model,
        text,
        text_mask,
        base_size,
        steps=base_steps,
        cfg_scale=base_cfg_scale,
        noise_scale=noise_scale,
        num_loops=base_num_loops or None,
        save_predictions=True,
        save_loop_states=True,
        loop_map_loops=loop_map_loops,
        offload_dtype=offload_dtype,
    )
    reference = ReferenceTrajectory.wrap(trajectory["pred_x0"])
    loop_maps = ReferenceTrajectory.wrap(trajectory["loop_maps"])
    outputs = [image]
    info: dict[str, object] = {"base_size": base_size, "stages": []}
    threshold = next((s.flat_threshold for s in stages if s.flat_threshold > 0.0), 0.0)
    keep = None
    for stage in stages:
        start = time.time()
        image, reference, stage_info = highres_refine_stage(
            model,
            text,
            text_mask,
            reference,
            loop_maps,
            stage,
            noise_scale=noise_scale,
            offload_dtype=offload_dtype,
            keep=keep if stage.flat_threshold > 0.0 else None,
        )
        outputs.append(image)
        if threshold > 0.0 and keep is None and len(outputs) == 2:
            # The mask source is the clean prediction of the first refinement stage:
            # the leftover grain of x, or of the native image, would lift the
            # Laplacian above the threshold everywhere and empty the mask.
            keep = flat_keep_mask(reference.at(max(reference.timesteps), device=image.device).clamp(-1, 1), threshold)
        info["stages"].append(
            {"size": stage.size, "shape": stage.shape, "seconds": round(time.time() - start, 1), **stage_info}
        )
        if stage.cutoff > 0.0:
            reference = _detail_carrying_reference(reference, image, stage.cutoff)
    model.train(was_training)
    return LoopHRResult(image, outputs, reference, loop_maps, info)


@torch.no_grad()
def loophr_from_image(
    model,
    text: torch.Tensor,
    text_mask: torch.Tensor,
    image: torch.Tensor,
    stages: Sequence[StageConfig] | None = None,
    target_sizes: Sequence[int | tuple[int, int]] = (2048, 4096),
    noise_scale: float = 2.0,
    offload_dtype: torch.dtype = torch.float16,
) -> LoopHRResult:
    """Refine an image of another base model (FLUX, SDXL, ...) to each target size.

    `image` [B, 3, H, W] in [-1, 1], typically 1024 x 1024, replaces the native
    Looped-DiT sample: it is the reference at every timestep (a constant
    trajectory), the flat mask is computed from it and shared by all stages, and
    no loop-convergence map is used. The default stages are the presets with
    `t_start = 0.8`, so the canvas starts closer to the given image.
    """
    was_training = model.training
    model.eval()
    stages = list(stages) if stages is not None else default_stages(target_sizes, t_start=0.8)
    if not stages:
        raise ValueError("no refinement stages: nothing to do")
    source = image.detach().float().cpu()
    threshold = next((s.flat_threshold for s in stages if s.flat_threshold > 0.0), 0.0)
    keep = flat_keep_mask(source, threshold) if threshold > 0.0 else None
    value = source.to(offload_dtype)
    reference = ReferenceTrajectory([0.0, 1.0], [value, value])
    outputs = [image]
    info: dict[str, object] = {"reference_size": tuple(image.shape[-2:]), "stages": []}
    for stage in stages:
        start = time.time()
        image, reference, stage_info = highres_refine_stage(
            model,
            text,
            text_mask,
            reference,
            None,
            stage,
            noise_scale=noise_scale,
            offload_dtype=offload_dtype,
            keep=keep if stage.flat_threshold > 0.0 else None,
        )
        outputs.append(image)
        info["stages"].append(
            {"size": stage.size, "shape": stage.shape, "seconds": round(time.time() - start, 1), **stage_info}
        )
        if stage is not stages[-1] and stage.cutoff > 0.0:
            reference = _detail_carrying_reference(reference, image, stage.cutoff)
    model.train(was_training)
    return LoopHRResult(image, outputs, reference, None, info)


def _detail_carrying_reference(reference: ReferenceTrajectory, image: torch.Tensor, cutoff: float) -> ReferenceTrajectory:
    """A reference trajectory whose bands above `cutoff` come from the image just made.

    Every timestep becomes `lowpass(reference_t) + (image - lowpass(image))`: the
    low band (composition) still follows the timestep-aligned trajectory, while
    the higher bands are the detail of the image this stage produced.
    """
    values = []
    # The trajectory lives on the CPU (offloaded): build the canvas-side term there.
    canvas = image.detach().float().cpu()
    canvas_high = canvas - lowpass_fft(canvas, cutoff)
    for value in reference.values:
        value = value.float()
        low = lowpass_fft(value, cutoff)
        carry = canvas_high
        if carry.shape[-2:] != low.shape[-2:]:
            carry = F.interpolate(carry, size=low.shape[-2:], mode="bicubic", align_corners=False)
        values.append((low + carry).to(reference.values[0].dtype))
    return ReferenceTrajectory(list(reference.timesteps), values)
