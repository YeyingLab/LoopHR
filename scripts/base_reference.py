"""Generate a 1024 x 1024 reference image with a larger base model, for `loophr.sample --reference-image`.

    pip install diffusers accelerate      # only this script needs them
    python scripts/base_reference.py --base sdxl --prompt "a red fox in a snowy forest" --out ref.png
    python -m loophr.sample --checkpoint checkpoints/looped-dit-b16.pt \
        --prompt "a red fox in a snowy forest" --reference-image ref.png --out fox_4k.png

Bases and their settings (guidance, steps):
    sdxl       stabilityai/stable-diffusion-xl-base-1.0   5.0, 30 (fp16-fix VAE)
    realvis    SG161222/RealVisXL_V4.0                    5.0, 30 (fp16-fix VAE)
    flux_dev   black-forest-labs/FLUX.1-dev               3.5, 28
    krea       black-forest-labs/FLUX.1-Krea-dev          4.5, 28
The FLUX models are gated on HuggingFace: accept their license and log in first (`hf auth login`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

BASES = {
    "sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", 5.0, 30),
    "realvis": ("SG161222/RealVisXL_V4.0", 5.0, 30),
    "flux_dev": ("black-forest-labs/FLUX.1-dev", 3.5, 28),
    "krea": ("black-forest-labs/FLUX.1-Krea-dev", 4.5, 28),
}
SDXL_VAE = "madebyollin/sdxl-vae-fp16-fix"


def load_pipeline(base: str, model_path: str | None, vae: str | None):
    path = model_path or BASES[base][0]
    if base in ("flux_dev", "krea"):
        from diffusers import FluxPipeline

        return FluxPipeline.from_pretrained(path, torch_dtype=torch.bfloat16).to("cuda")
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline

    kwargs = {}
    if vae != "none":  # the original SDXL VAE overflows in fp16; diffusers then upcasts it to fp32
        kwargs["vae"] = AutoencoderKL.from_pretrained(vae or SDXL_VAE, torch_dtype=torch.float16)
    return StableDiffusionXLPipeline.from_pretrained(path, torch_dtype=torch.float16, variant="fp16", **kwargs).to("cuda")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", choices=list(BASES), default="sdxl")
    parser.add_argument("--prompt", required=True, action="append", help="repeat for several prompts")
    parser.add_argument("--out", default="reference.png", help="output file; one file per prompt if several")
    parser.add_argument("--seed", type=int, default=42, help="seed of the first prompt; prompt i uses seed + i")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--model-path", help="local copy of the base model (default: the HuggingFace id above)")
    parser.add_argument("--vae", help=f"SDXL bases: VAE id or path (default {SDXL_VAE}); 'none' keeps the model's own")
    parser.add_argument("--guidance", type=float, help="override the base's guidance scale")
    parser.add_argument("--steps", type=int, help="override the base's number of steps")
    args = parser.parse_args()

    _, guidance, steps = BASES[args.base]
    pipe = load_pipeline(args.base, args.model_path, args.vae)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, prompt in enumerate(args.prompt):
        image = pipe(
            prompt,
            height=args.size,
            width=args.size,
            guidance_scale=args.guidance or guidance,
            num_inference_steps=args.steps or steps,
            generator=torch.Generator("cuda").manual_seed(args.seed + i),
        ).images[0]
        path = out if len(args.prompt) == 1 else out.with_name(f"{out.stem}_{i}{out.suffix}")
        image.save(path)
        print(f"saved {path} ({args.base}, {image.width}x{image.height})")


if __name__ == "__main__":
    main()
