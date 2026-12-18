#!/usr/bin/env bash
# Phase 5: 3-example GSM8K smoke test with the official LoopCD Ouro baseline path.
# Runs the preflight first unless SKIP_PREFLIGHT=1.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

if [[ "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
  bash "$ROOT/scripts/run_baseline_preflight.sh"
fi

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

if [[ ! -s "$ROOT/models/ouro-1.4b_snapshot.txt" ]]; then
  echo "error: missing models/ouro-1.4b_snapshot.txt; run scripts/prepare_ouro_model.sh first" >&2
  exit 2
fi
export MODEL_PATH="$(cat "$ROOT/models/ouro-1.4b_snapshot.txt")"

# The shim passes LOOPED_DATASET_REVISION from the config into datasets.load_dataset.
exec python -m analysis.run_experiment \
  --config configs/experiments/baseline_ouro14b_gsm8k_smoke.json \
  --results-dir results/raw \
  "$@"
