# LoopHR

Training-free high-resolution image generation with a looped diffusion transformer.

[![arXiv](https://img.shields.io/badge/arXiv-2612.09152-b31b1b.svg)](https://arxiv.org/abs/2612.09152)

<p align="center"><img src="assets/teaser.jpg" width="100%" alt="LoopHR results from 4096 x 4096 to 6272 x 2688, and Patch-FID and time at 4K"/></p>

LoopHR turns a frozen [Looped-DiT](https://huggingface.co/sensenova/Looped-DiT-B16), trained only at
512 x 512, into a 2K / 4K text-to-image generator. Every model call stays at the native resolution:
the large canvas is built from overlapping native windows and refined stage by stage
(512 -> 1024 -> 2048 -> 4096). Nothing is trained or fine-tuned.

- **Timestep-aligned reference.** The native sample records its clean prediction at every timestep;
  each stage is guided by the prediction of the same timestep, in the low frequencies only.
- **Adaptive loop depth.** All windows run two loop passes; the windows whose loop state is still
  changing continue to four, so compute goes where the image still needs detail.

<p align="center"><img src="assets/framework.jpg" width="100%" alt="LoopHR overview: time-aligned reference trajectory, window sampling, detail-aware loop allocation, decaying low-pass guidance"/></p>

## Installation

Python 3.10+ and a CUDA build of PyTorch 2.1 or newer:

```bash
pip install -r requirements.txt
```

Download a Looped-DiT checkpoint (the FLAN-T5-Large text encoder is fetched from HuggingFace on first use):

```bash
hf download sensenova/Looped-DiT-B16 looped-dit-b16.pt --local-dir checkpoints
```

## Usage

```bash
python -m loophr.sample --checkpoint checkpoints/looped-dit-b16.pt \
    --prompt "a red fox in a snowy forest at dawn, highly detailed" --out fox.png
```

This writes a 4096 x 4096 image (stages 1024, 2048, 4096). `bash scripts/demo.sh` downloads the
checkpoint and generates a few examples into `outputs/`. Useful options:

| Option | Meaning |
| --- | --- |
| `--target-sizes 1024 2048` | stop at 2K; one size per stage |
| `--target-sizes 1024x576 2048x1152 3840x2160` | rectangular canvas (`WxH`); the native image is placed with `--fit-mode fit` (default), `stretch` or `crop` |
| `--save-stages` | also save the native image and every stage |
| `--tile-batch-size N` | windows per model call; larger is faster and uses more memory |
| `--seed`, `--steps`, `--cfg-scale` | seed, Euler steps and guidance of the native sample (defaults 0, 100, 6.0) |
| `--reference-image ref.png` | refine an image of another base model instead (see below); default sizes 2048 4096 |

From Python:

```python
import torch
from loophr.pipeline import TextEncoder, generate_highres, load_model

device = torch.device("cuda")
model, cfg = load_model("checkpoints/looped-dit-b16.pt", device)
text_encoder = TextEncoder(cfg.text_encoder, cfg.prompt_length, device)
torch.manual_seed(0)
images, _ = generate_highres(model, text_encoder, ["a red fox in a snowy forest at dawn"],
                             target_sizes=(1024, 2048, 4096), noise_scale=cfg.noise_scale)
images[0].save("fox.png")
```

### On a larger base model

LoopHR also refines the 1024 x 1024 image of another base model (SDXL, RealVisXL, FLUX.1-dev,
FLUX.1-Krea): the image takes the place of the native sample and is the reference at every
timestep, and the stages are 2048 and 4096 with `t_start = 0.8`. Looped-DiT still does all the
refinement.

```bash
pip install diffusers accelerate      # only for scripts/base_reference.py
python scripts/base_reference.py --base sdxl --prompt "a red fox in a snowy forest at dawn" --out ref.png
python -m loophr.sample --checkpoint checkpoints/looped-dit-b16.pt \
    --prompt "a red fox in a snowy forest at dawn" --reference-image ref.png --out fox_sdxl_4k.png
```

`--base` is `sdxl`, `realvis`, `flux_dev` or `krea` (the FLUX models are gated on HuggingFace).
Any 1024 x 1024 image works as a reference; from Python, use `loophr.pipeline.generate_from_image`.

The per-stage settings (steps, start time, guidance strength and cutoff, flat threshold) are the
presets in `loophr/highres.py` (`_PRESETS`); `default_stages(sizes, **overrides)` builds them and
accepts one value or one value per stage for any `StageConfig` field.

## Code

| File | Content |
| --- | --- |
| `loophr/highres.py` | LoopHR: reference trajectory, tiled prediction with adaptive depth, guidance, stages |
| `loophr/pipeline.py` | text encoder, checkpoint loading, `generate_highres` |
| `loophr/sample.py` | command line |
| `looped_dit/` | the Looped-DiT backbone (model, Euler sampler, checkpoint config), from its official implementation |
| `scripts/demo.sh` | a few examples (native cascade, 2K, 16:9, SDXL reference) |
| `scripts/base_reference.py` | a 1024 reference image from SDXL, RealVisXL or FLUX (diffusers) |

## Acknowledgments

LoopHR runs on [Looped-DiT](https://huggingface.co/sensenova/Looped-DiT-B16); the `looped_dit/`
package comes from its official implementation, which builds on
[MiniT2I](https://github.com/PeppaKing8/minit2i-jax).

## License

[MIT](LICENSE).
