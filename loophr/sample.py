"""Generate high-resolution images with LoopHR (training-free, on a frozen Looped-DiT).

    python -m loophr.sample --checkpoint looped-dit-b16.pt --prompt "a red fox in a snowy forest" --out fox.png

The image is sampled at the model's native 512 x 512 and refined stage by stage to
--target-sizes (default 1024 2048 4096). A size may also be WxH for a rectangular
canvas, e.g. --target-sizes 1024x576 2048x1152 3840x2160.

With --reference-image, an image of another base model (FLUX, SDXL, ...; see
scripts/base_reference.py) takes the place of the native sample and is refined to
2048 and 4096 (default):

    python -m loophr.sample --checkpoint looped-dit-b16.pt --prompt "..." --reference-image flux_1024.png --out out.png
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from PIL import Image

from .highres import default_stages, parse_canvas_size
from .pipeline import TextEncoder, generate_from_image, generate_highres, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="Looped-DiT checkpoint (.pt)")
    parser.add_argument("--prompt", required=True, action="append", help="repeat for several prompts")
    parser.add_argument("--target-sizes", nargs="+",
                        help="one canvas per stage: 2048, or WxH such as 1920x1080 "
                             "(default: 1024 2048 4096, or 2048 4096 with --reference-image)")
    parser.add_argument("--reference-image", action="append", type=Path,
                        help="image of another base model to refine instead of the native sample; "
                             "one per --prompt, in the same order")
    parser.add_argument("--fit-mode", choices=["fit", "stretch", "crop"], default=None,
                        help="placement of the square native image on a rectangular canvas (default: fit)")
    parser.add_argument("--steps", type=int, default=100, help="Euler steps of the native sample")
    parser.add_argument("--cfg-scale", type=float, default=6.0, help="guidance of the native sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tile-batch-size", type=int, default=2, help="windows per model call (memory knob)")
    parser.add_argument("--text-encoder", help="override the text encoder name or path stored in the checkpoint")
    parser.add_argument("--out", default="loophr.png", help="output file; one file per prompt if several")
    parser.add_argument("--save-stages", action="store_true", help="also write the image of every stage")
    parser.add_argument("--save-config", type=Path, help="write the resolved stage settings as JSON")
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, cfg = load_model(args.checkpoint, device)
    text_encoder = TextEncoder(args.text_encoder or cfg.text_encoder, cfg.prompt_length, device)

    if args.reference_image and len(args.reference_image) != len(args.prompt):
        parser.error(f"--reference-image needs one image per --prompt, got {len(args.reference_image)} for {len(args.prompt)}")
    default_sizes = ["2048", "4096"] if args.reference_image else ["1024", "2048", "4096"]
    sizes = [parse_canvas_size(value) for value in (args.target_sizes or default_sizes)]
    # reference-image mode starts each stage closer to the given image
    t_start = 0.8 if args.reference_image else None
    stages = default_stages(sizes, fit_mode=args.fit_mode, tile_batch_size=args.tile_batch_size, t_start=t_start)
    if args.save_config:
        args.save_config.write_text(json.dumps({
            "prompt": args.prompt, "seed": args.seed, "checkpoint": str(args.checkpoint),
            "reference_image": [str(p) for p in args.reference_image or []],
            "base_steps": args.steps, "base_cfg_scale": args.cfg_scale,
            "noise_scale": cfg.noise_scale, "stages": [asdict(s) for s in stages],
        }, indent=2) + "\n")

    torch.manual_seed(args.seed)
    if args.reference_image:
        references = [Image.open(path).convert("RGB") for path in args.reference_image]
        if len({im.size for im in references}) > 1:
            parser.error("all reference images must have the same size")
        images, stage_images = generate_from_image(
            model, text_encoder, args.prompt, references, sizes, stages=stages,
            noise_scale=cfg.noise_scale, return_stages=args.save_stages,
        )
    else:
        images, stage_images = generate_highres(
            model, text_encoder, args.prompt, sizes, stages=stages, base_size=cfg.image_size,
            steps=args.steps, cfg_scale=args.cfg_scale, noise_scale=cfg.noise_scale, return_stages=args.save_stages,
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    names = [out] if len(images) == 1 else [out.with_name(f"{out.stem}_{i}{out.suffix}") for i in range(len(images))]
    for i, (image, path) in enumerate(zip(images, names)):
        image.save(path)
        print(f"saved {path} ({image.width}x{image.height})")
        for index, stage in enumerate(stage_images):
            stage_path = path.with_name(f"{path.stem}_stage{index}{path.suffix}")
            stage[i].save(stage_path)
            print(f"saved {stage_path}")


if __name__ == "__main__":
    main()
