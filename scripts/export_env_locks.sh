#!/usr/bin/env bash
# Re-export exact installed package sets for each Conda env into environments/locks/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command -v conda >/dev/null 2>&1 || { echo "error: conda not found" >&2; exit 2; }
mkdir -p "$ROOT/environments/locks"
for name in loopcd loopvq-serve loopvq-eval loopvq-build main; do
  if conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -qx "$name"; then
    conda run -n "$name" python -m pip freeze \
      > "$ROOT/environments/locks/${name}.pip.txt"
    conda list -n "$name" --explicit \
      > "$ROOT/environments/locks/${name}.conda.txt"
    echo "[lock] $name"
  else
    echo "[skip] $name (not created)"
  fi
done
