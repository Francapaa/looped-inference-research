#!/usr/bin/env bash
# Guarded launcher for the full official GSM8K baseline (requires explicit approval).
# Usage: APPROVE_FULL_BASELINE=1 bash scripts/run_baseline_official.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

if [[ "${APPROVE_FULL_BASELINE:-0}" != "1" ]]; then
  echo "Refusing to start full baseline: set APPROVE_FULL_BASELINE=1 only after explicit human approval." >&2
  exit 2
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

exec python -m analysis.run_experiment \
  --config configs/experiments/baseline_ouro14b_gsm8k_official.json \
  --results-dir results/raw \
  --approve \
  "$@"
