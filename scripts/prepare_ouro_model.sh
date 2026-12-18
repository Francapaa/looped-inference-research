#!/usr/bin/env bash
# Download the pinned Ouro-1.4B snapshot and apply LoopCD's official cache patch.
# Must be run inside the loopcd environment (needs huggingface_hub + torch/transformers for preflight later).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"

REVISION="${OURO_REVISION:-574fa66cb8bf5abdc979642d01cf2b79b16bfab1}"
PYTHON="${PYTHON:-python}"

"$PYTHON" "$ROOT/scripts/download_model.py" \
  --repo-id ByteDance/Ouro-1.4B \
  --revision "$REVISION" \
  --hf-home "$HF_HOME"

# Official LoopCD helper. It patches modeling_ouro.py inside HF_HOME (keeping a
# .bak_pre_patch) and is idempotent. Upstream files under implementations/ are untouched.
"$PYTHON" "$ROOT/implementations/LoopCD/loopcd/ouro/patch_ouro_cache.py" \
  --model ByteDance/Ouro-1.4B \
  --hf-home "$HF_HOME"

echo "Ouro snapshot pointer: $ROOT/models/ouro-1.4b_snapshot.txt"
echo "HF_HOME: $HF_HOME"
