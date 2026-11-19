#!/usr/bin/env bash
# Download the Looped-DiT checkpoint (if missing) and generate the README demos into outputs/.
#   bash scripts/demo.sh                 # all three demos
#   CKPT=/path/to/looped-dit-b16.pt bash scripts/demo.sh
# The FLAN-T5-Large text encoder is downloaded by transformers on first use (or set TEXT_ENCODER).
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT=${CKPT:-checkpoints/looped-dit-b16.pt}
OUT=${OUT:-outputs}
mkdir -p "$OUT"
if [ ! -f "$CKPT" ]; then
  hf download sensenova/Looped-DiT-B16 looped-dit-b16.pt --local-dir "$(dirname "$CKPT")"
fi
extra=()
[ -n "${TEXT_ENCODER:-}" ] && extra+=(--text-encoder "$TEXT_ENCODER")

# 512 -> 1024 -> 2048 -> 4096, every stage saved
python -m loophr.sample --checkpoint "$CKPT" "${extra[@]}" --save-stages --out "$OUT/fox.png" \
    --prompt "a red fox in a snowy forest at dawn, highly detailed fur, soft golden light"

# 2K
python -m loophr.sample --checkpoint "$CKPT" "${extra[@]}" --target-sizes 1024 2048 --out "$OUT/nook.png" \
    --prompt "a cozy reading nook by a large window, rain outside, warm lamp light, bookshelves"

# 16:9 up to 3840 x 2160
python -m loophr.sample --checkpoint "$CKPT" "${extra[@]}" --target-sizes 1024x576 2048x1152 3840x2160 \
    --tile-batch-size 8 --out "$OUT/lake.png" \
    --prompt "a mountain lake at sunrise, mist over the water, pine forest, wide landscape photograph"

# On a larger base model (needs: pip install diffusers accelerate). Set BASE=none to skip.
if [ "${BASE:-sdxl}" != none ]; then
  P="a red fox in a snowy forest at dawn, highly detailed fur, soft golden light"
  python scripts/base_reference.py --base "${BASE:-sdxl}" --prompt "$P" --out "$OUT/fox_${BASE:-sdxl}_ref1024.png"
  python -m loophr.sample --checkpoint "$CKPT" "${extra[@]}" --prompt "$P" \
      --reference-image "$OUT/fox_${BASE:-sdxl}_ref1024.png" --out "$OUT/fox_${BASE:-sdxl}_4k.png"
fi
