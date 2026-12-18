#!/usr/bin/env bash
# Phase 1 + 3 bootstrap for an approved Ubuntu CUDA host.
# Does NOT provision cloud instances, download model weights, or run benchmarks.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "== hardware snapshot =="
bash "$ROOT/scripts/check_host.sh" "$ROOT/docs/hardware.remote.json"

echo "== upstream checkouts =="
bash "$ROOT/scripts/setup_upstreams.sh"

echo "== isolated environments =="
bash "$ROOT/scripts/setup_envs.sh"

echo "Setup complete. Next (after review/approval):"
echo "  conda run -n loopcd bash scripts/prepare_ouro_model.sh"
echo "  conda run -n loopcd bash scripts/run_baseline_smoke.sh"
