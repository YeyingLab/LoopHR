"""Text encoder, checkpoint loading and image generation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, T5EncoderModel

from looped_dit.config import TrainConfig
from looped_dit.diffusion import euler_sample
from looped_dit.model import LoopedMMDiT

from .highres import StageConfig, loophr_from_image, loophr_sample


class TextEncoder:
    """Frozen FLAN-T5 encoder; prompts are padded to prompt_length tokens."""

    def __init__(self, name: str, prompt_length: int, device: torch.device):
        self.prompt_length = prompt_length
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name, model_max_length=prompt_length)
        self.model = T5EncoderModel.from_pretrained(name).to(device).eval().requires_grad_(False)

    def tokenize(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.tokenizer(
            prompts, max_length=self.prompt_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return tokens["input_ids"].to(self.device), tokens["attention_mask"].to(self.device)

    @torch.no_grad()
    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def load_model(
    checkpoint: str | Path, device: torch.device, dtype: torch.dtype = torch.bfloat16, weights: str = "ema"
) -> tuple[LoopedMMDiT, TrainConfig]:
    """Build the model described by a checkpoint's config and load its (EMA) weights."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = TrainConfig.from_dict(ckpt["config"])
    model = LoopedMMDiT(**cfg.model_kwargs())
    model.load_state_dict(ckpt[weights])
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False), cfg


def to_pil(images: torch.Tensor) -> list[Image.Image]:
    images = (images.float().clamp(-1, 1) * 127.5 + 128.0).clamp(0, 255).to(torch.uint8)
    return [Image.fromarray(image) for image in images.permute(0, 2, 3, 1).cpu().numpy()]


@torch.no_grad()
def generate(
    model: LoopedMMDiT,
    text_encoder: TextEncoder,
    prompts: list[str],
    image_size: int = 512,
    steps: int = 100,
    cfg_scale: float = 6.0,
    num_loops: int | None = None,
    noise_scale: float = 2.0,
) -> list[Image.Image]:
    """One image per prompt; seed torch beforehand for reproducible noise."""
    input_ids, mask = text_encoder.tokenize(prompts)
    dtype = next(model.parameters()).dtype
    text = text_encoder.encode(input_ids, mask).to(dtype)
    images = euler_sample(model, text, mask, image_size, steps, cfg_scale, noise_scale, num_loops)
    return to_pil(images)


@torch.no_grad()
def generate_highres(
    model: LoopedMMDiT,
    text_encoder: TextEncoder,
    prompts: list[str],
    target_sizes: Sequence[int | tuple[int, int]] = (1024, 2048, 4096),
    stages: Sequence[StageConfig] | None = None,
    base_size: int | None = None,
    steps: int = 100,
    cfg_scale: float = 6.0,
    num_loops: int | None = None,
    noise_scale: float = 2.0,
    return_stages: bool = False,
) -> tuple[list[Image.Image], list[list[Image.Image]]]:
    """LoopHR: sample at the native resolution, then refine to every target size.

    A target size is a side length or a (height, width) pair, so 16:9 and 9:16
    canvases (for example (1080, 1920) and (1920, 1080)) work like a square one;
    the windows stay at the model's square native resolution.

    Returns (images, stage_images): one final image per prompt, and, when
    `return_stages`, one image list per stage ordered [native, target 1, ...].
    Seed torch beforehand for reproducible noise.
    """
    input_ids, mask = text_encoder.tokenize(prompts)
    dtype = next(model.parameters()).dtype
    text = text_encoder.encode(input_ids, mask).to(dtype)
    result = loophr_sample(
        model,
        text,
        mask,
        stages=stages,
        base_size=base_size,
        base_steps=steps,
        base_cfg_scale=cfg_scale,
        base_num_loops=num_loops,
        target_sizes=target_sizes,
        noise_scale=noise_scale,
    )
    stage_images = [to_pil(stage) for stage in result.stages] if return_stages else []
    return to_pil(result.image), stage_images


def from_pil(images: Sequence[Image.Image]) -> torch.Tensor:
    """PIL images of one size -> [B, 3, H, W] in [-1, 1]."""
    arrays = [np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0 for image in images]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)


@torch.no_grad()
def generate_from_image(
    model: LoopedMMDiT,
    text_encoder: TextEncoder,
    prompts: list[str],
    images: Sequence[Image.Image],
    target_sizes: Sequence[int | tuple[int, int]] = (2048, 4096),
    stages: Sequence[StageConfig] | None = None,
    noise_scale: float = 2.0,
    return_stages: bool = False,
) -> tuple[list[Image.Image], list[list[Image.Image]]]:
    """LoopHR on the image of another base model: refine `images` (one per prompt) to every target size.

    Returns (images, stage_images) as `generate_highres`, the first stage image being
    the given reference. Seed torch beforehand for reproducible noise.
    """
    if len(images) != len(prompts):
        raise ValueError(f"one reference image per prompt: {len(images)} images for {len(prompts)} prompts")
    input_ids, mask = text_encoder.tokenize(prompts)
    dtype = next(model.parameters()).dtype
    text = text_encoder.encode(input_ids, mask).to(dtype)
    result = loophr_from_image(model, text, mask, from_pil(images), stages=stages, target_sizes=target_sizes,
                               noise_scale=noise_scale)
    stage_images = [to_pil(stage) for stage in result.stages] if return_stages else []
    return to_pil(result.image), stage_images

