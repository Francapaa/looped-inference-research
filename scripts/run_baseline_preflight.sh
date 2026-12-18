#!/usr/bin/env bash
# Phase 4 check: load Ouro-1.4B and verify recurrent cache inference on CUDA.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

if [[ -z "${CONDA_DEFAULT_ENV:-}" || "${CONDA_DEFAULT_ENV}" != "loopcd" ]]; then
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate loopcd
  else
    echo "error: activate the loopcd Conda env (conda not found on PATH)" >&2
    exit 2
  fi
fi

python - <<'PY'
import sys
try:
    import torch, transformers, datasets
except Exception as exc:
    print(f"error: loopcd dependencies not importable: {exc}", file=sys.stderr)
    sys.exit(2)
if not torch.cuda.is_available():
    print("error: CUDA is not available in this environment/host", file=sys.stderr)
    sys.exit(2)
if transformers.__version__ != "4.54.1":
    print(f"warning: expected transformers 4.54.1, found {transformers.__version__}", file=sys.stderr)
print(f"preflight env: torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__}")
PY

if [[ ! -s "$ROOT/models/ouro-1.4b_snapshot.txt" ]]; then
  echo "error: missing models/ouro-1.4b_snapshot.txt; run scripts/prepare_ouro_model.sh first" >&2
  exit 2
fi
export MODEL_PATH="$(cat "$ROOT/models/ouro-1.4b_snapshot.txt")"
if [[ ! -d "$MODEL_PATH" ]]; then
  echo "error: snapshot directory recorded in models/ouro-1.4b_snapshot.txt does not exist: $MODEL_PATH" >&2
  exit 2
fi

exec python -m analysis.run_experiment \
  --config configs/experiments/baseline_ouro14b_preflight.json \
  --results-dir results/raw \
  "$@"
